# Training YOLOv6 Enhanced Model on Kaggle

## Overview
This guide will help you train your enhanced YOLOv6 model on Kaggle's free GPU resources.

## Prerequisites
- Kaggle account (free): https://www.kaggle.com/
- Your dataset organized in the correct format

---

## Step 1: Prepare Your Dataset for Kaggle

### Option A: Create a Kaggle Dataset (Recommended)

1. **Zip your dataset folder:**
   - Open PowerShell in your project directory
   - Run: `Compress-Archive -Path dataset -DestinationPath tomato_dataset.zip`

2. **Upload to Kaggle:**
   - Go to https://www.kaggle.com/datasets
   - Click "New Dataset"
   - Upload `tomato_dataset.zip`
   - Set title: "Tomato Leaf Disease Dataset"
   - Make it private or public (your choice)
   - Click "Create"

### Option B: Use Kaggle's Dataset Upload API

```bash
# Install Kaggle API
pip install kaggle

# Configure your API token (download from kaggle.com/settings)
# Place kaggle.json in: C:\Users\seinp\.kaggle\

# Create dataset metadata
kaggle datasets create -p dataset -m "Tomato Leaf Disease Dataset"
```

---

## Step 2: Create a New Kaggle Notebook

1. Go to https://www.kaggle.com/code
2. Click "New Notebook"
3. **IMPORTANT: Enable GPU**
   - Click "Accelerator" in the right sidebar
   - Select "GPU T4 x2" or "GPU P100"
4. Name it: "YOLOv6 Tomato Disease Detection Training"

---

## Step 3: Add Your Dataset to the Notebook

1. In the notebook, click "+ Add Data" (right sidebar)
2. Search for your uploaded dataset
3. Click "Add"

---

## Step 4: Copy the Training Code

Open the file `kaggle_training_code.py` (in this project) and copy all the code into your Kaggle notebook cells.

Or use the notebook template: `kaggle_notebook_template.ipynb`

---

## Step 5: Run the Training

1. Click "Save Version" → "Save & Run All"
2. Wait for training to complete (may take 2-4 hours for 200 epochs on GPU)
3. Download trained weights from Output section

---

## Expected Training Time

- **CPU (local)**: ~40-60 hours for 200 epochs ❌
- **Kaggle GPU T4**: ~2-4 hours for 200 epochs ✅
- **Kaggle GPU P100**: ~3-5 hours for 200 epochs ✅

---

## Kaggle Quota

- **GPU Hours**: 30 hours per week (free tier)
- **Session Timeout**: 12 hours max per session
- **Tip**: Save checkpoints every 20 epochs to avoid losing progress

---

## Troubleshooting

### "Out of Memory" Error
- Reduce batch size in the training command: `--batch 16` or `--batch 8`
- Reduce image size: `--img_size 512`

### "Session Timeout"
- Your training will automatically save checkpoints
- Resume training with `--resume` flag

### "Dataset Not Found"
- Check the dataset path in Kaggle's input directory
- Usually: `/kaggle/input/your-dataset-name/`

---

## After Training

Your trained model will be saved in:
- `/kaggle/working/runs/train/tomato_disease_enhanced/`

Download files:
- `weights/best_ckpt.pt` - Best model weights
- `weights/last_ckpt.pt` - Last epoch weights
- All training logs and metrics

---

## Tips for Success

1. **Test with 5 epochs first** to ensure everything works
2. **Use batch size 32** for best results (reduce if OOM error)
3. **Monitor GPU usage** in Kaggle's resource panel
4. **Save checkpoints frequently** with `--save_ckpt_on_last_n_epoch 20`
5. **Use validation metrics** to prevent overfitting

---

## Next Steps After Training

1. Download the best weights (`best_ckpt.pt`)
2. Test the model on your validation/test set
3. Run inference on new images
4. Deploy the model for production use

Good luck with your training! 🚀


