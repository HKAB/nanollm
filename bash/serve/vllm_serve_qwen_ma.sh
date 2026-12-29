#!/usr/bin/env bash
# Text-only Qwen-MA on the same Enroot image as vllm_serve_enroot.sh.
set -euo pipefail
root=/mnt/data/users/truongnp5/uv_env/nanoqwen35
model=$root/exports/qwen-ma-opd-1790
name=qwen-ma-opd
port=8032
node=
image=/mnt/data/slurm/images/vllm+vllm-openai+v0.25.0-cu129-ubuntu2404.sqsh
logs=/home/truongnp5/workspace/vllm/logs
while getopts "p:w:n:N:h" opt; do
    case "$opt" in
        p) port=$OPTARG ;;
        w) model=$OPTARG ;;
        n) name=$OPTARG ;;
        N) node=$OPTARG ;;
        *) echo "Usage: bash $0 [-p port] [-N worker-3] [-w model-directory] [-n alias]"; exit 0 ;;
    esac
done
[[ $port =~ ^[0-9]{1,5}$ ]] && (( 10#$port > 0 && 10#$port < 65536 )) || exit 2
for file in model.safetensors config.json tokenizer.json chat_template.jinja; do
    [[ -s "$model/$file" ]] || { echo "Missing $model/$file" >&2; exit 1; }
done
mkdir -p "$logs"
placement=()
if [[ -n "$node" ]]; then placement=(--nodelist="$node"); fi
echo "Serving $name from $model on port $port. Logs: $logs/logs_<jobid>.{out,err}"
sbatch --nodes=1 --account=truongnp5 --partition=main --job-name=qwen-ma-serve \
    "${placement[@]}" --time="${TIME_LIMIT:-24:00:00}" --gres=gpu:1 --cpus-per-task=8 --mem=64G \
    --container-image="$image" --container-mounts="/mnt/data:/mnt/data,$logs:$logs" \
    --container-workdir="$root" --output="$logs/logs_%j.out" --error="$logs/logs_%j.err" \
    /dev/stdin "$model" "$name" "$port" <<'JOB'
#!/bin/bash
set -euo pipefail
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
python3 -m pip install --no-index --no-deps --force-reinstall /mnt/data/users/truongnp5/cache/vllm-extra-wheels/torchcodec-0.11.0+cpu-cp312-*.whl
echo "Node $(hostname) port $3"
exec vllm serve "$1" --served-model-name "$2" --port "$3" \
    --language-model-only --tensor-parallel-size 1 --max-model-len 32768 \
    --max-num-seqs 16 --max-num-batched-tokens 8192 --gpu-memory-utilization 0.7 \
    --no-enable-prefix-caching --enforce-eager --chat-template-content-format string
JOB
