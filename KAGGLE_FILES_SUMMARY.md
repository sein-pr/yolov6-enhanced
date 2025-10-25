# 📚 Kaggle Training Files - Complete Guide

## 🎯 START HERE!

You now have everything you need to train your enhanced YOLOv6 model on Kaggle's free GPUs!

---

## 📁 Files You Have

### 1. **Quick Reference** ⭐ **START WITH THESE**

| File | Purpose | When to Use |
|------|---------|-------------|
| `KAGGLE_CHECKLIST.txt` | Step-by-step checklist | First time setup |
| `HOW_TO_USE_KAGGLE.txt` | How to copy code to Kaggle | When you're ready to add code |
| `KAGGLE_QUICKSTART.md` | 5-minute quick start | If you're familiar with Kaggle |

### 2. **Training Code**

| File | Purpose | What's Inside |
|------|---------|---------------|
| `kaggle_training_code.py` | **MAIN FILE** - Complete training script | All code for enhanced YOLOv6 |
| `SIMPLE_NOTEBOOK_TEMPLATE.md` | Quick notebook template | Simplified version for standard YOLOv6 |

### 3. **Detailed Documentation**

| File | Purpose | When to Use |
|------|---------|-------------|
| `KAGGLE_SETUP_GUIDE.md` | Comprehensive guide | When you need detailed instructions |
| `KAGGLE_FILES_SUMMARY.md` | This file! | Overview of all files |

---

## 🚀 Quick Start (3 Steps)

### Step 1: Prepare Dataset (2 minutes)
```powershell
Compress-Archive -Path dataset -DestinationPath tomato_dataset.zip
```

### Step 2: Upload to Kaggle
1. Go to https://www.kaggle.com/datasets
2. Upload `tomato_dataset.zip`
3. Create new notebook at https://www.kaggle.com/code
4. **Enable GPU!** (Settings → Accelerator → GPU T4)

### Step 3: Add Training Code
**Easiest Method:**
1. Open `kaggle_training_code.py` on your PC
2. Ctrl+A (select all) → Ctrl+C (copy)
3. Paste into Kaggle notebook
4. Click "Save & Run All"

✅ Done! Wait 2-4 hours, download results!

---

## 📖 Which File Should I Use?

### I'm brand new to Kaggle
→ **Read:** `KAGGLE_CHECKLIST.txt`  
→ **Then:** Follow the checklist step by step

### I've used Kaggle before
→ **Read:** `KAGGLE_QUICKSTART.md`  
→ **Copy:** `kaggle_training_code.py`

### I want standard YOLOv6 (not enhanced)
→ **Use:** `SIMPLE_NOTEBOOK_TEMPLATE.md`  
→ Copy cells 1-5 only

### I want the enhanced model (CBAM + BiRepGFPN)
→ **Use:** `kaggle_training_code.py`  
→ Copy all cells 1-12

### Something went wrong
→ **Check:** `KAGGLE_SETUP_GUIDE.md` → Troubleshooting section  
→ **Or:** `HOW_TO_USE_KAGGLE.txt` → Troubleshooting

---

## 🎓 Training Options

### Option A: Standard YOLOv6 (Faster setup)
- **Time to setup**: 5 minutes
- **Training time**: 2-3 hours (200 epochs)
- **Use**: `SIMPLE_NOTEBOOK_TEMPLATE.md` (cells 1-5)
- **Good for**: Quick baseline, testing

### Option B: Enhanced YOLOv6 (Better accuracy)
- **Time to setup**: 10 minutes
- **Training time**: 2-4 hours (200 epochs)
- **Use**: `kaggle_training_code.py` (all cells)
- **Good for**: Production model, better small object detection
- **Features**: CBAM attention + BiRepGFPN with P2 fusion

---

## 📋 Complete Workflow

```
1. Prepare Dataset
   └─→ Compress dataset folder to ZIP

2. Upload to Kaggle
   └─→ Create dataset
   └─→ Create notebook
   └─→ Enable GPU ⚡

3. Add Training Code
   └─→ Option A: Copy-paste kaggle_training_code.py
   └─→ Option B: Create cells from template

4. Run Training
   └─→ Test: 5 epochs (10 min)
   └─→ Full: 200 epochs (2-4 hrs)

5. Download Results
   └─→ Go to Output tab
   └─→ Download ZIP file
   └─→ Extract locally
   └─→ Use best_ckpt.pt for inference
```

---

## ⚙️ Configuration Quick Reference

### Reduce Batch Size (if Out of Memory)
```python
--batch 32  # Change to:
--batch 16  # or
--batch 8
```

### Quick Test (5 epochs)
```python
--epochs 200  # Change to:
--epochs 5
```

### Reduce Image Size (faster training)
```python
--img-size 640  # Change to:
--img-size 512
```

---

## 🆘 Common Issues & Solutions

| Issue | Solution | Where to Fix |
|-------|----------|--------------|
| Dataset not found | Update dataset path | Cell 5 in code |
| Out of memory | Reduce batch size | Cell 9: `--batch 16` |
| No GPU | Enable accelerator | Settings → Accelerator |
| Code error | Check Console tab | Bottom of Kaggle page |
| Slow training | Verify GPU enabled | Check Console for "CUDA" |

---

## 📊 What You'll Get

After training completes, download `yolov6_disease_detection_results.zip`:

```
results/
├── weights/
│   ├── best_ckpt.pt          ← Use this for inference!
│   └── last_ckpt.pt
├── training_results.txt       ← All metrics
├── training_results.png       ← Performance graphs
├── inference_samples/         ← Test predictions
└── model_config.py            ← Config used
```

---

## 🎯 Recommended First-Time Flow

1. **Read** `KAGGLE_CHECKLIST.txt` (5 min)
2. **Prepare** dataset ZIP (2 min)
3. **Upload** to Kaggle (5 min)
4. **Copy** `kaggle_training_code.py` to notebook (1 min)
5. **Test** with 5 epochs first (10 min)
6. **Run** full 200 epochs (2-4 hrs)
7. **Download** results!

**Total active time: ~15 minutes**  
**Total waiting time: 2-4 hours**

---

## 💡 Pro Tips

✅ **Always test with 5 epochs first** to catch errors early  
✅ **Monitor the Console tab** to see training progress  
✅ **Check GPU usage** in Session Options  
✅ **Save your notebook** after each successful run  
✅ **Download results immediately** when done  

---

## 🔗 Helpful Links

- **Kaggle Datasets**: https://www.kaggle.com/datasets
- **Kaggle Notebooks**: https://www.kaggle.com/code
- **Your Kaggle Account**: https://www.kaggle.com/account
- **Kaggle GPU Quota**: Settings → Account → Accelerator

---

## 📞 Next Steps

1. ✅ You have all the files
2. ✅ You understand the options
3. ✅ You know which files to use

**Now go to:** `KAGGLE_CHECKLIST.txt` and start! 🚀

---

## 🎉 Summary

You're all set! Follow the checklist, copy the training code, and let Kaggle's GPUs do the work. Your trained model will be ready in a few hours.

**Questions while training?**
- Check `HOW_TO_USE_KAGGLE.txt` → Troubleshooting
- Check `KAGGLE_SETUP_GUIDE.md` → Detailed help
- Monitor the Console tab in Kaggle

**Good luck with your training! 🍅🌿🚀**


