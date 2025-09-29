MODEL="Llama-3-8B"
COMPR_PATH="/home/yerg/EvoPress/log/Meta-Llama-3-8Bcond_layer_prune_config_non_lcb_ucb_2.txt"  # Modify this path to point to your local folder
DEFAULT_LEVEL=8 # all layers quantized to 4 bit

export CUDA_VISIBLE_DEVICES=0 # 使用第0块GPU

if [[ $MODEL == Llama-2-7B ]]; then
    MODEL_ID=meta-llama/Llama-2-7b-hf
elif [[ $MODEL == Llama-3-8B ]]; then
    MODEL_ID=meta-llama/Meta-Llama-3-8B
elif [[ $MODEL == Meta-Llama-3.1-8B ]]; then
    MODEL_ID=meta-llama/Llama-3.1-8B
elif [[ $MODEL == Mistral-7B ]]; then
    MODEL_ID=mistralai/Mistral-7B-v0.3
elif [[ $MODEL == Llama-2-13B ]]; then
    MODEL_ID=meta-llama/Llama-2-13b-hf
else
    echo "Unknown model"
    exit 1
fi

# for non-uniform compression pass the config path instead of default level (see lmeval.py for more details)
MODEL_LOADING_KWARGS=${MODEL_LOADING_KWARGS:-"--sparse_config_path $COMPR_PATH --sparse_default_level $DEFAULT_LEVEL"}

python lmeval.py \
    --model hf \
    --model_args pretrained=$MODEL_ID,low_cpu_mem_usage=True,dtype=float16 \
    $MODEL_LOADING_KWARGS \
    --sparse_weights_path "/mnt/data1/yerg/EvoPress/model_path_Meta-Llama-3" \
    --tasks arc_easy,arc_challenge,winogrande,hellaswag,piqa \
    --batch_size 16