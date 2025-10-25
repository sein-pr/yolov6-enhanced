# 🚀 Quick Start: Train on Kaggle (5 Minutes)

## Step 1: Prepare Dataset (On Your PC)

```powershell
# Compress your dataset folder
Compress-Archive -Path dataset -DestinationPath tomato_dataset.zip
```

## Step 2: Upload to Kaggle

1. Go to https://www.kaggle.com/datasets
2. Click "**New Dataset**"
3. Upload `tomato_dataset.zip`
4. Title: "Tomato Leaf Disease Dataset"
5. Click "**Create**"

## Step 3: Create Notebook

1. Go to https://www.kaggle.com/code
2. Click "**New Notebook**"
3. **CRITICAL**: Click "**Accelerator**" → Select "**GPU T4 x2**" or "**GPU P100**"
4. Name it: "YOLOv6 Disease Detection"

## Step 4: Add Dataset

1. In notebook, click "+ Add Data" (right sidebar)
2. Search for your "Tomato Leaf Disease Dataset"
3. Click "**Add**"

## Step 5: Add Code to Notebook

**Option A: Create cells manually** (Recommended)
1. In Kaggle notebook, create cells and copy code sections from `kaggle_training_code.py`
2. Split by "CELL X:" comments for better organization

**Option B: Upload the Python file**
1. Upload `kaggle_training_code.py` to Kaggle notebook files
2. Run: `!python /kaggle/input/your-code-file/kaggle_training_code.py`

**Option C: Copy-paste all at once**
1. Open `kaggle_training_code.py` on your PC
2. Select ALL (Ctrl+A), Copy (Ctrl+C)
3. Paste into first Kaggle notebook cell
4. Click "**Save Version**" → "**Save & Run All**"

---

## Step 6: Start Training

1. Click "**Save Version**" → "**Save & Run All**"
2. Wait 2-4 hours ⏱️
3. Download results from Output section! 📥

---

## What You'll Get

After training completes, you'll have:

✅ `best_ckpt.pt` - Your trained model  
✅ `training_results.txt` - All metrics  
✅ `training_results.png` - Performance graphs  
✅ `inference_samples/` - Test predictions  

All packaged in: `yolov6_disease_detection_results.zip`

---

## Quick Settings

### Test First (5 epochs, ~10 min)
Change line in Cell 9:
```python
--epochs 5 \  # instead of 200
```

### Out of Memory?
Reduce batch size:
```python
--batch 16 \  # or 8 if still OOM
```

### Speed Up
Reduce image size:
```python
--img-size 512 \  # instead of 640
```

---

## Troubleshooting

❌ **"Dataset not found"**  
→ Update path in Cell 5 manually

❌ **"Out of memory"**  
→ Reduce `--batch` to 16 or 8

❌ **"Module not found"**  
→ Re-run Cell 1 (Installation)

---

## Pro Tips

💡 **First Time?** Run with `--epochs 5` to test everything works  
💡 **Monitor Progress**: Check "Console" tab during training  
💡 **GPU Usage**: Click "Session Options" to see GPU memory  
💡 **Save Progress**: Kaggle auto-saves every 20 minutes  

---

## After Training

Download your results and copy `best_ckpt.pt` back to your local PC:

```
C:\Users\seinp\Documents\yolov6 config\YOLOv6\weights\best_ckpt.pt
```

Then run inference locally:
```cmd
python tools/infer.py --weights weights/best_ckpt.pt --source path/to/test/images
```

---

## Need Help?

- Check Cell outputs for error messages
- Kaggle Discussions: https://www.kaggle.com/discussions
- YOLOv6 Issues: https://github.com/meituan/YOLOv6/issues

Good luck! 🍀🍅

