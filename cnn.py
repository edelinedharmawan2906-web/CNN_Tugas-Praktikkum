import os
import tensorflow as tf
import matplotlib.pyplot as plt
import os
import random
import numpy as np

from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Conv2D, MaxPooling2D, Dropout, Flatten


#os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
#-----1. duplicate data-----

data_path = "dataset/"
base_dir = os.path.join(data_path)

# diubah paksa jadi ukuran 224 x 224 pixel.
IMAGE_SIZE = 224 #model input size
# AI akan belajar dalam kelompok-kelompok kecil berisi 64 foto sekali jalan.
BATCH_SIZE = 64

# Komputer melihat warna sebagai angka 0 sampai 255. 
# Angka segitu terlalu besar buat hitung-hitungan matematika AI. 
# Jadi, kita ubah (bagi dengan 255) supaya angkanya jadi kecil (antara 0 sampai 1). 
# Ini biar AI belajarnya lebih cepat.

# menyisihkan 20% dari total foto untuk "Ujian" (validasi), dan sisanya 80% untuk "Belajar" (training). 
# Jadi AI tidak menghafal kunci jawaban.
datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rescale = 1./255,
        validation_split=0.2)

# Mengambil foto dari folder (base_dir).
# Ukurannya diubah jadi 224x224.
# Diambilnya per 64 foto.
# subset='training': Ini mengambil jatah 80% foto tadi untuk AI belajar.
train_generator = datagen.flow_from_directory(
        base_dir,
        target_size=(IMAGE_SIZE, IMAGE_SIZE),
        batch_size = BATCH_SIZE,
        subset='training')

# subset='validation': Ini mengambil jatah 20% sisanya untuk menguji AI (apakah AI sudah pintar atau belum).
val_generator = datagen.flow_from_directory(
        base_dir,
        target_size=(IMAGE_SIZE, IMAGE_SIZE),
        batch_size = BATCH_SIZE,
        subset='validation')

#visualisasi
# Kode ini bertujuan untuk melihat secara visual apakah gambar yang sudah diproses itu benar atau tidak
for _ in range(5):
    img, label = next(train_generator)
    print(img.shape)   #  (1,256,256,3)
    plt.imshow(img[0])
    plt.show()
    
# kode ini memastikan bentuk data (dimensi) sudah sesuai dengan yang diharapkan oleh AI.    
for image_batch,label_batch in train_generator:
    break
image_batch.shape, label_batch.shape

# IMG_SHAPE = (..., 3): Kita memberi tahu arsitek model: "Nanti pintu masuk datanya ukurannya segini ya, dan gambarnya berwarna (kode 3 artinya RGB: Merah, Hijau, Biru)." Kalau fotonya hitam putih, angkanya biasanya 1.
# num_classes = 9: "Nanti AI ini harus memilih 1 jawaban dari 9 pilihan kategori." (Misalnya: Kucing, Anjing, Ayam, dll).
# model = Sequential(): "Oke, ayo mulai bangun tumpukan lapisan otak (layer) secara berurutan dari depan ke belakang." Ini ibarat meletakkan batu pertama bangunan.
IMG_SHAPE = (IMAGE_SIZE, IMAGE_SIZE, 3)
num_classes=9
model = Sequential()
 
#------------------------------------
# Conv Block 1: 32 Filters, MaxPool.
#------------------------------------
# Conv2D(filters=32, kernel_size=3...):
# Bayangkan kamu punya 32 kaca pembesar berbeda.
# Kaca pembesar ini (kernel) berukuran 3x3 pixel.
# Mereka digeser ke seluruh gambar untuk mencari pola dasar seperti garis lurus, garis lengkung, atau sudut.
model.add(Conv2D(filters=32, kernel_size=3, padding='same', activation='relu', input_shape=IMG_SHAPE))
model.add(Conv2D(filters=32, kernel_size=3, padding='same', activation='relu'))
# MaxPooling2D(pool_size=(2, 2)):
# Setelah dilihat, gambarnya diperkecil (diringkas).
# Kita cuma ambil bagian yang paling penting (pixel dengan nilai tertinggi) dari setiap kotak 2x2. 
# Ini biar komputer kerjanya lebih ringan dan fokus ke fitur utama saja.
model.add(MaxPooling2D(pool_size=(2, 2)))
# "mematikan" 10% (0.1) sel saraf secara acak saat belajar. 
# Jadi AI dipaksa belajar dari gambaran umum, bukan cuma menghafal satu ciri spesifik.
model.add(Dropout(0.1)) 
#------------------------------------
# Conv Block 2: 64 Filters, MaxPool.
#------------------------------------
# filternya naik jadi 64.
# Karena gambar sudah diringkas di tahap sebelumnya, sekarang AI mencoba menggabungkan garis-garis tadi menjadi bentuk.
# Misalnya: "Oh, garis lengkung + garis lurus ini sepertinya membentuk telinga atau mata."
model.add(Conv2D(filters=64, kernel_size=3, padding='same', activation='relu'))
model.add(Conv2D(filters=64, kernel_size=3, padding='same', activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

# Flatten the convolutional features.
#------------------------------------
# Flatten():
# Data gambar itu bentuknya kotak (2 Dimensi). Tapi "Otak pemikir" (Dense layer) butuh data yang lurus.
# Perintah ini menggepengkan data kotak tadi menjadi satu baris panjang (vektor)
model.add(Flatten())
# Dense(512, activation='relu'):
# Ini adalah 512 sel saraf yang saling terhubung. Mereka berdiskusi: "Tadi ada bentuk telinga panjang, ada kumis... kayaknya ini kelinci deh."
model.add(Dense(512, activation='relu'))
# mengubah angka-angka diskusi tadi menjadi persentase peluang.
model.add(Dense(num_classes, activation='softmax'))

# optimizer='rmsprop'
# Ini adalah algoritma yang bertugas memperbaiki kesalahan.
# loss='categorical_crossentropy' (Kalkulator Kesalahan)
# Fungsinya: Ini adalah rumus matematika untuk menghitung seberapa fatal kesalahannya
# metrics=['accuracy'] (Rapor Nilai)
# Fungsinya: Ini adalah angka yang kita (manusia) lihat untuk memantau kemajuan.
model.compile(optimizer='rmsprop', 
              loss='categorical_crossentropy', 
              metrics=['accuracy'],
             )

# model.summary() (Cek Kelengkapan)
# Artinya: "Tampilkan ringkasan struktur otak yang sudah kita bangun tadi."
# Komputer akan mencetak tabel panjang yang berisi daftar lapisan (layers) modelmu. 
# Ini seperti mengecek daftar bawaan sebelum berangkat sekolah, memastikan semua "sel otak" sudah terpasang dengan benar.
model.summary()
# 1 Epoch = 1 kali siswa selesai membaca seluruh materi dari halaman awal sampai akhir. 
# Karena AI itu murid yang butuh pengulangan, kita suruh dia baca ulang materinya 20 kali supaya benar-benar paham.
epochs = 20
# train_generator: Buku pelajaran utamanya.
# validation_data=val_generator: Soal Try Out. Setiap kali selesai 1 putaran belajar (epoch), AI disuruh mengerjakan soal ini untuk melihat kemajuannya.
# history = ...: "Tolong catat nilai harianmu di buku harian bernama history." AI akan mencatat:
# Apakah dia makin pintar? (Akurasi naik)
# Apakah kesalahannya makin sedikit? (Loss turun)
history = model.fit(train_generator,
                    epochs=epochs,
                    validation_data=val_generator)

# model.evaluate(...) (Ujian Akhir)
loss, acc = model.evaluate(val_generator, verbose=1)#start plotting here

# mengambil data dari "buku harian" tadi untuk persiapan membuat grafik (visualisasi).
# hasil data data ini akan ditampilkan per epoch (putaran belajar)

# Nilai ketepatan saat latihan
acc = history.history['accuracy']
# Nilai ketepatan saat Try Out (Validasi)
val_acc = history.history['val_accuracy']
# Nilai kesalahan saat latihan
loss = history.history['loss']
# Nilai kesalahan saat Try Out
val_loss = history.history['val_loss']


# Kode ini akan menggambar dua grafik penting supaya kamu bisa melihat perkembangan belajarnya dengan jelas.

# Grafik Atas: Tingkat Kepintaran (Accuracy)
plt.figure(figsize=(8, 8))
plt.subplot(2, 1, 1)
plt.plot(acc, label='Training Accuracy')
plt.plot(val_acc, label='Validation Accuracy')
plt.legend(loc='lower right')
plt.ylabel('Accuracy')
plt.ylim([min(plt.ylim()),1])
plt.title('Training and Validation Accuracy')

# Grafik Bawah: Tingkat Kesalahan (Loss)
plt.subplot(2, 1, 2)
plt.plot(loss, label='Training Loss')
plt.plot(val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.ylabel('Cross Entropy')
plt.title('Training and Validation Loss')
plt.xlabel('epoch')
plt.show()