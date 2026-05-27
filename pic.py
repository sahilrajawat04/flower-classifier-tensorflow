import cv2
import os 
import tensorflow as tf
import numpy as np


rosep = "d:/tensorflow/flowers/rose"
tulip = 'd:/tensorflow/flowers/tulip'

x = []
y = []


for file in os.listdir(rosep):
    imgp = rosep + '/' + file
    img = cv2.imread(imgp)
    if img is not None:
        img = cv2.resize(img, (50, 50)) 
        img = img.flatten()
        img = img / 255.0
        x.append(img)
        y.append(0)


for file in os.listdir(tulip):
    imgp = tulip + '/' + file
    img = cv2.imread(imgp)
    if img is not None:
        img = cv2.resize(img, (50, 50))
        img = img.flatten()
        img = img / 255.0
        x.append(img)
        y.append(1)


x = np.array(x, dtype=np.float32)
y = np.array(y, dtype=np.float32)

x = tf.constant(x)
y = tf.constant(y)

inputs = 50 * 50 * 3


w = tf.Variable(tf.random.normal([inputs], dtype=tf.float32))
b = tf.Variable(0.0)
lr = 0.01


for epoch in range(1000):
    with tf.GradientTape() as tape:
        z = tf.reduce_sum(x * w, axis=1) + b
        ypred = tf.sigmoid(z)
        

        loss = -tf.reduce_mean(y * tf.math.log(ypred + 1e-7) + (1 - y) * tf.math.log(1 - ypred + 1e-7))


    dw, db = tape.gradient(loss, [w, b])
    w.assign_sub(lr * dw)
    b.assign_sub(lr * db)

    if epoch % 100 == 0:
        print(f'Epoch {epoch} - Loss: {loss.numpy()}')


prediction = tf.where(ypred > 0.5, 1, 0)
accuracy = tf.reduce_mean(tf.cast(prediction == tf.cast(y, tf.int32), tf.float32))
print(f'\nFinal Training Accuracy: {accuracy.numpy()}')

testimg = cv2.imread('d:/tensorflow/mtulip.jpg')
if testimg is not None:
    testimg = cv2.resize(testimg, (50, 50))
    testimg = testimg.flatten()
    testimg = testimg / 255.0
    testimg = tf.constant(testimg, dtype=tf.float32)

    xtest = tf.reduce_sum(testimg * w) + b
    prediction = tf.sigmoid(xtest)

    print(f'Prediction Confidence: {prediction.numpy()}')

    if prediction.numpy() > 0.5:
        print('Result: tulip')
    else:
        print('Result: rose')
else:
    print("Test image not found at specified path.")