import argparse
import os
import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning import loggers as pl_loggers
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor


import wasr.models as models
from wasr.train import LitModel
from wasr.utils import ModelExporter, EpochPrinter, load_weights
from datasets.lars import LaRSDataset, ResolutionBatchSampler
from datasets.transforms import get_augmentation_transform, PytorchHubNormalization


DEVICE_BATCH_SIZE = 4
NUM_CLASSES = 3
PATIENCE = None
LOG_STEPS = 20
NUM_WORKERS = 8
PREFETCH_FACTOR = 2
NUM_GPUS = 1 # All visible GPUs
RANDOM_SEED = None
OUTPUT_DIR = 'output'
PRETRAINED_DEEPLAB = True
PRECISION = 32
MODEL = "ewasr_resnet18"
EXPORT_EVERY = 10
BACKBONE_WEIGHTS = None
MONITOR_VAR = 'val/miou'
MONITOR_VAR_MODE = 'max'
NOISE_STD = [0.012, 0.028]



def get_arguments(input_args=None):
    """Parse all the arguments provided from the CLI.

    Returns:
      A list of parsed arguments.
    """
    parser = argparse.ArgumentParser(description="DeepLab-ResNet Network", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--train_config", type=str,
                        help="Path to the training dataset configuration.")
    parser.add_argument("--val_config", type=str,
                        help="Path to the validation dataset configuration.")
    parser.add_argument("--batch_size", type=int, default=DEVICE_BATCH_SIZE,
                        help="Minibatch size (number of samples) used on each device.")
    parser.add_argument("--validation", action="store_true",
                        help="Report performance on validation set and use early stopping.")
    parser.add_argument("--num_classes", type=int, default=NUM_CLASSES,
                        help="Number of classes to predict (including background).")
    parser.add_argument("--patience", type=int, default=PATIENCE,
                        help="Patience for early stopping (how many epochs to wait without increase).")
    parser.add_argument("--log_steps", type=int, default=LOG_STEPS,
                        help="Number of steps between logging variables.")
    parser.add_argument("--gpus", default=NUM_GPUS,
                        help="Number of gpus (or GPU ids) used for training.")
    parser.add_argument("--workers", type=int, default=NUM_WORKERS,
                        help="Number of workers used for data loading.")
    parser.add_argument("--prefetch_factor", type=int, default=PREFETCH_FACTOR,
                        help="Batches prefetched per worker. Lowering this reduces /dev/shm usage, which scales as workers * prefetch_factor * batch_size.")
    parser.add_argument("--source_power", type=float, default=None,
                        help="Sample training images per source, each source weighted by its image count to this power (0.5 = square root). Off by default.")
    parser.add_argument("--source_boost", type=str, nargs='*', default=None,
                        help="Extra weight per source on top of --source_power, e.g. isonade:2 atlantis:2.")
    parser.add_argument("--epoch_samples", type=int, default=None,
                        help="Images drawn per epoch with --source_power. Defaults to the number of images in the manifest.")
    parser.add_argument("--random_seed", type=int, default=RANDOM_SEED,
                        help="Random seed to have reproducible results.")
    parser.add_argument("--pretrained", type=bool, default=PRETRAINED_DEEPLAB,
                        help="Use pretrained DeepLab weights.")
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR,
                        help="Directory where the output will be stored (models and logs)")
    parser.add_argument("--model_name", type=str, required=True,
                        help="Name of the model. Used to create model and log directories inside the output directory.")
    parser.add_argument("--pretrained_weights", type=str, default=None,
                        help="Path to the pretrained weights to be used.")
    parser.add_argument("--model", type=str, choices=models.model_list, default=MODEL,
                        help="Which model architecture to use for training.")
    parser.add_argument("--backbone_weights", type=str, default=BACKBONE_WEIGHTS,
                        help="timm pretrained tag for the backbone, e.g. a1_in1k, or a path to a backbone .pth (e.g. from COCO-Stuff pretraining). Uses torchvision weights if unset.")
    parser.add_argument("--export_every", type=int, default=EXPORT_EVERY,
                        help="Export a standalone .pth every n epochs (0 disables).")
    parser.add_argument("--monitor_metric", type=str, default=MONITOR_VAR,
                        help="Validation metric to monitor for early stopping and best model saving.")
    parser.add_argument("--monitor_metric_mode", type=str, default=MONITOR_VAR_MODE, choices=['min', 'max'],
                        help="Maximize or minimize the monitored metric.")
    parser.add_argument("--no_augmentation", action="store_true",
                        help="Disable on-the-fly image augmentation of the dataset.")
    parser.add_argument("--noise_std", type=float, nargs=2, default=NOISE_STD,
                        help="Min and max standard deviation of the Gaussian noise augmentation, as a fraction of the pixel range.")
    parser.add_argument("--precision", default=PRECISION, type=int, choices=[16,32],
                        help="Floating point precision.")

    parser = LitModel.add_argparse_args(parser)

    args = parser.parse_args(input_args)

    # ensure validation if config given
    if args.val_config:
        args.validation = True

    return args

def train_wasr(args):
    # Use or create random seed
    args.random_seed = pl.seed_everything(args.random_seed)

    normalize_t = PytorchHubNormalization()

    transform = None
    # Data augmentation
    if not args.no_augmentation:
        transform = get_augmentation_transform(args.noise_std)

    prefetch_factor = args.prefetch_factor if args.workers > 0 else None

    train_ds = LaRSDataset(args.train_config, transform=transform, normalize_t=normalize_t)
    source_boost = {name: float(weight) for name, weight in (item.rsplit(':', 1) for item in args.source_boost or [])}
    train_sampler = ResolutionBatchSampler(train_ds.sample_sizes(), args.batch_size, train=True, seed=args.random_seed, sources=train_ds.sample_sources(), source_power=args.source_power, source_boost=source_boost, epoch_samples=args.epoch_samples)
    train_dl = DataLoader(train_ds, batch_sampler=train_sampler, num_workers=args.workers, prefetch_factor=prefetch_factor)

    val_dl = None
    if args.validation:
        val_ds = LaRSDataset(args.val_config, normalize_t=normalize_t, include_original=True)
        val_sampler = ResolutionBatchSampler(val_ds.sample_sizes(), args.batch_size, train=False)
        val_dl = DataLoader(val_ds, batch_sampler=val_sampler, num_workers=args.workers, prefetch_factor=prefetch_factor)

    model = models.get_model(args.model, num_classes=args.num_classes, pretrained=args.pretrained, mixer=args.mixer, enricher=args.enricher, project=args.project, backbone_weights=args.backbone_weights, pyramid=args.pyramid, sim_interp=args.sim_interp)

    if args.pretrained_weights is not None:
        print(f"Loading weights from: {args.pretrained_weights}")
        state_dict = load_weights(args.pretrained_weights)
        model.load_state_dict(state_dict)

    val_widths = sorted({w for w, h in val_ds.buckets}) if args.validation else ()
    model = LitModel(model, args.num_classes, args, val_widths=val_widths)

    logs_path = os.path.join(args.output_dir, 'logs')
    logger = pl_loggers.TensorBoardLogger(logs_path, args.model_name)
    logger.log_hyperparams(args)

    monitor = args.monitor_metric if args.validation else None
    callbacks = [ModelExporter(every_n_epochs=args.export_every, monitor=monitor, mode=args.monitor_metric_mode, metadata={'sim_interp': args.sim_interp}), LearningRateMonitor(logging_interval='step'), EpochPrinter()]
    if args.validation and args.patience is not None:
        callbacks.append(EarlyStopping(monitor=args.monitor_metric, patience=args.patience, mode=args.monitor_metric_mode))

    devices = args.gpus
    if isinstance(devices, str) and devices.isdigit():
        devices = int(devices)

    precision = {16: '16-mixed', 32: '32-true'}.get(args.precision, args.precision)

    trainer = pl.Trainer(logger=logger,
                         accelerator='gpu',
                         devices=devices,
                         max_epochs=args.epochs,
                         callbacks=callbacks,
                         enable_checkpointing=False,
                         sync_batchnorm=True,
                         use_distributed_sampler=False,
                         log_every_n_steps=args.log_steps,
                         precision=precision)
    trainer.fit(model, train_dl, val_dl)


def main():
    args = get_arguments()
    print(args)

    train_wasr(args)


if __name__ == '__main__':
    main()