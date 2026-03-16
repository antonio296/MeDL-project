# Anomaly Detection in Segnali ECG con Deep Learning

Questo repository contiene un progetto di Deep Learning sviluppato in PyTorch per il rilevamento di anomalie nelle serie temporali di elettrocardiogrammi (ECG). L'obiettivo è identificare battiti cardiaci anomali addestrando modelli generativi e di ricostruzione esclusivamente sui dati di battiti "Normali" (approccio di *Semi-Supervised Anomaly Detection*).

## Dataset
Il progetto utilizza il dataset **ECG5000**, che contiene 5000 sequenze temporali di elettrocardiogrammi. 
Le etichette presenti nel dataset sono state mappate come segue:
* **1**: Normal (Battito normale)
* **2**: PVC (Premature Ventricular Contraction)
* **3**: R on T
* **4**: SP (Supraventricular Premature)
* **5**: UB (Unclassified Beat)

*Nota: Durante la fase di addestramento vengono passati al modello solo i campioni etichettati come "Normal" (1). I campioni anomali vengono utilizzati unicamente nel set di test per valutare la capacità del modello di identificare pattern mai visti (outlier detection).*

## Architetture Implementate
Il notebook esplora diverse architetture di reti neurali basate su layer LSTM (Long Short-Term Memory) per catturare le dipendenze temporali dei segnali:
* **ECGNet**: Un Autoencoder LSTM profondo (3 layer di codifica e 3 di decodifica).
* **LSTMAE**: Un'architettura Autoencoder LSTM alternativa, modulare e separata in classi `Encoder` e `Decoder`.
* **ECGVAE**: Un Variational Autoencoder (VAE) basato su LSTM, che introduce uno spazio latente stocastico parametrizzato (con loss combinata L1 + Kullback-Leibler divergence).

## Tecniche di Classificazione (Inferenza)
Per determinare se un segnale ricostruito è un'anomalia, il sistema valuta l'errore di ricostruzione (Loss L1 tra input e output). Sono state implementate diverse strategie di sogliatura (*thresholding*) per separare le anomalie dai dati normali:
* **Soglia Manuale**: Valore statico predefinito.
* **Soglia di Kapur (Entropia)**: Calcolo automatico della soglia basato sulla massimizzazione dell'entropia dell'istogramma degli errori di ricostruzione.
* **KDE (Kernel Density Estimation)**: Stima della densità di probabilità degli errori per identificare gli outlier.
* **KNN Density**: Rilevamento delle anomalie basato sulla distanza dei k-nearest neighbors.

## Flusso di Lavoro del Notebook
1. Data Loading & Pre-Processing: Caricamento, merging, e visualizzazione esplorativa dei segnali normali e anomali (con intervalli di confidenza). Splitting in Train, Val e Test set.

2. Training: Cicli di addestramento personalizzati con ottimizzatori Adam/AdamW e tracking delle loss di training e validazione.

3. Inferenza e Calcolo Metriche: Estrazione degli errori di ricostruzione e applicazione dei metodi KDE, KNN e Kapur. Generazione di Classification Report (Accuracy, Precision, Recall, F1-Score) e Matrici di Confusione.

## Requisiti e Installazione
```bash
pip install numpy pandas matplotlib seaborn scikit-learn torch tqdm
