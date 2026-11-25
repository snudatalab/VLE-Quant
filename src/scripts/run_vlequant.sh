GPU_ID=${1:-0}

echo "============================================================"
echo "Running: clip_base_16 W4A4 Alpha=0.01 Beta=10 (GPU=0)"
echo "============================================================"
CUDA_VISIBLE_DEVICES=$GPU_ID python main.py \
    --backbone clip_base_16 \
    --quant repq-vit \
    --w_bits 4 --a_bits 4 \
    --calib_dataset vle_calib \
    --output_csv results.csv \
    --vle_alpha 0.01 \
    --vle_beta 10