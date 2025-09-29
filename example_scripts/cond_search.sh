#MODEL="meta-llama/Llama-2-7b" meta-llama/Llama-3.1-8B meta-llama/Meta-Llama-3-8B
#Meta-Llama-3-8B
MODEL="meta-llama/llama-2-13b-hf"  #Llama-3.1-8B
#MODEL="microsoft/Phi-3-medium-128k-instruct"
#MODEL="mistralai/Mistral-7B-v0.3" # 32 for Mistral-7B-v0.3
CALIB_DATA="fineweb_edu"

SEQUENCE_LENGTH=4096 #4096 8192, 4096 for llama-2-13b-hf, 8192 for Mistral-7B-v0.3 and Meta-Llama-3-8B
CALIB_TOKENS=131072
pref_bs=16   #16 for Llama-2-13b-hf, 32 for "mistralai/Mistral-7B-v0.3", and 8 for "meta-llama/Meta-Llama-3-8B"
coef=0.5
n_steps=1000
CONFIG_PATH="/home/yerg/EvoPress/log"  # Modify this path to point to your local folder
export CUDA_VISIBLE_DEVICES=0 #使用第0块GPU
GENERATIONS=40 #$(awk "BEGIN {print int(($SPARSITY*32)*(32-($SPARSITY*32))/1.5)}") # k*(n-k)/1.5 (n: #blocks, k: #removed)

#echo "Running with SPARSITY=$SPARSITY and GENERATIONS=$GENERATIONS"  改了offspring 10
# initially_generated  180 for llama 2, 64 for llama 3 and mistral
python cond_drop_search.py  \
    --model_name_or_path $MODEL \
    --calibration_data $CALIB_DATA \
    --calibration_tokens $CALIB_TOKENS \
    --calibration_sequence_length $SEQUENCE_LENGTH \
    --eval_sequence_length $SEQUENCE_LENGTH \
    --generations $GENERATIONS \
    --pref_bs $pref_bs\
    --coef $coef \
    --n_steps $n_steps \
    --offspring 10 \
    --population_size 1 \
    --initially_generated 180 \
    --initial_tokens 2048 \
    --survivors_per_selection 2 1 \
    --tokens_per_selection 2048 32768 \
    --dtype float16 \
    --attn_implementation flash_attention_2 \
    --use_fast_tokenizer \
    --eval_every 5 \
    --eval_datasets "fineweb_edu" "wikitext2" "c4" \
    --fitness_fn 'ppl' \
    --drop_config_dir $CONFIG_PATH \
    --log_wandb




 

  
    