#!/bin/bash
cd "$(dirname "$0")"
mkdir -p output

COMMON="--train_config configs/lars_train.yaml --val_config configs/lars_val.yaml --model ewasr_resnet34 --validation --batch_size 12 --gpus 2 --workers 2 --prefetch_factor 1 --sim_interp bilinear --random_seed 0"
INTERVAL=60

names=()
pids=()

run() {
	local name=$1 gpus=$2 port=$3
	shift 3
	echo "starting $name on GPUs $gpus, log in output/$name.log"
	CUDA_VISIBLE_DEVICES=$gpus MASTER_PORT=$port NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 nohup python train.py $COMMON --model_name "$name" "$@" > "output/$name.log" 2>&1 &
	names+=("$name")
	pids+=($!)
}

any_running() {
	for pid in "${pids[@]}"; do
		if kill -0 "$pid" 2>/dev/null; then
			return 0
		fi
	done
	return 1
}

report() {
	echo "--- $(date '+%H:%M:%S')"
	for i in "${!names[@]}"; do
		local log="output/${names[$i]}.log"
		if kill -0 "${pids[$i]}" 2>/dev/null; then
			local line=$(grep '^epoch ' "$log" | tail -n 1)
			echo "${names[$i]}: ${line:-starting up}"
		else
			echo "${names[$i]}: exited, last line: $(tail -n 1 "$log")"
		fi
	done
}

#run d9_rn18_lr12e-6_66k 6,7 29534 --model ewasr_resnet18 --train_config configs/distill_train.yaml --val_config configs/lars166_val_manifest.json --learning_rate 1.2e-5 --epochs 40 --epoch_samples 40000 --source_power 0.5 --source_boost isonade:2
#run d3_lr8e-6_33k 8,9 29503 --train_config configs/distill_train.yaml --learning_rate 8e-6 --epochs 40 --epoch_samples 20000 --source_power 0.5 --source_boost isonade:2

while any_running; do
	sleep $INTERVAL
	report
done

wait
