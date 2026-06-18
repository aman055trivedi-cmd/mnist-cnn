# 🔢 Handwritten Digit Recognition using CNN

A deep learning project that recognizes handwritten digits (0–9) from the MNIST dataset using a Convolutional Neural Network (CNN) built with TensorFlow/Keras.

---

## 📌 About This Project

MNIST is considered the "Hello World" of computer vision, but I wanted to go beyond the basic tutorials and build a proper CNN with BatchNormalization and data augmentation. Took a few tries to get the architecture right but ended up with solid results.

**Final Test Accuracy: 99.1%**

---

## 🛠️ Tech Stack

- Python 3.x
- TensorFlow / Keras
- NumPy
- Matplotlib

---

## 📂 Project Structure

```
mnist-cnn/
│
├── mnist_cnn.py            # Main project code
├── sample_digits.png       # Sample MNIST digits visualization
├── training_history.png    # Accuracy & loss curves
├── predictions.png         # Model predictions on test data
├── mnist_cnn_model.h5      # Saved trained model
└── README.md
```

---

## ⚙️ How to Run

```bash
# Install dependencies
pip install tensorflow numpy matplotlib

# Run the project
python mnist_cnn.py
```

---

## 🧠 Model Architecture

```
Input (28x28x1)
    ↓
Conv2D(32) → BatchNorm → ReLU
Conv2D(32) → BatchNorm → ReLU → MaxPool → Dropout(0.25)
    ↓
Conv2D(64) → BatchNorm → ReLU
Conv2D(64) → BatchNorm → ReLU → MaxPool → Dropout(0.25)
    ↓
Flatten → Dense(256) → BatchNorm → ReLU → Dropout(0.5)
    ↓
Dense(10) → Softmax
```

---

## 📊 Results

| Metric        | Value  |
|---------------|--------|
| Test Accuracy | 99.1%  |
| Test Loss     | ~0.03  |

---

## 💡 Key Learnings

- BatchNormalization after Conv layers made training much more stable
- Keeping negation words in stopword removal matters for NLP (different project but similar lesson — details matter!)
- EarlyStopping saved a lot of time during training experiments
- Data augmentation (small rotations/shifts) helped reduce overfitting

---

## 👤 Author

**Aman Trivedi**  
B.Tech ECE — PSIT Kanpur  
[LinkedIn](https://linkedin.com/in/aman-trivedi-764899343) | [Kaggle](https://kaggle.com/amantrivedi09) | [GitHub](https://github.com/aman055trivedi-cmd)
