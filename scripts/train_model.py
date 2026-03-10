import json
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.optim import AdamW
from tqdm import tqdm

# Modèle de base qu'on va utiliser (BERT pré-entraîné)
MODEL_NAME = "bert-base-uncased"

# Fichiers contenant les données d'entraînement et de validation
TRAIN_FILE = "dataset_prêt_utilisation/train_pairs.jsonl"
DEV_FILE = "dataset_prêt_utilisation/dev_pairs.jsonl"

# Paramètres d'entraînement
BATCH_SIZE = 8     # nombre d'exemples traités en même temps
EPOCHS = 3         # nombre de fois où on parcourt tout le dataset
LR = 2e-5          # learning rate (vitesse d'apprentissage du modèle)
MAX_LEN = 512      # longueur maximale des séquences


# On crée une classe Dataset pour charger nos données
class InsertDataset(Dataset):

    def __init__(self, file, tokenizer):

        # liste qui va contenir tous les exemples
        self.examples = []

        # tokenizer utilisé pour transformer le texte en tokens
        self.tokenizer = tokenizer

        # lecture du fichier ligne par ligne
        with open(file) as f:
            for line in f:
                # chaque ligne est un objet JSON
                self.examples.append(json.loads(line))

    def __len__(self):
        # retourne le nombre total d'exemples
        return len(self.examples)

    def __getitem__(self, idx):

        # on récupère un exemple précis
        ex = self.examples[idx]

        # on reconstruit le texte avec :
        # le contexte avant, la phrase à insérer et le contexte après
        # les [SEP] servent à séparer les différentes parties
        text = (
            ex["prev"]
            + " [SEP] "
            + ex["insert"]
            + " [SEP] "
            + ex["next"]
        )

        # tokenisation du texte pour l'envoyer au modèle
        encoding = self.tokenizer(
            text,
            truncation=True,          # coupe si le texte est trop long
            padding="max_length",     # ajoute du padding jusqu'à MAX_LEN
            max_length=MAX_LEN,
            return_tensors="pt"       # retourne des tenseurs PyTorch
        )

        # on enlève la dimension inutile ajoutée par le tokenizer
        item = {k: v.squeeze() for k, v in encoding.items()}

        # on ajoute le label (0 ou 1) associé à cet exemple
        item["labels"] = torch.tensor(ex["label"])

        return item


# fonction qui sert à évaluer le modèle sur le jeu de validation
def evaluate(model, dataloader, device):

    # mode évaluation (désactive dropout etc.)
    model.eval()

    correct = 0
    total = 0

    # pas besoin de calculer les gradients pendant l'évaluation
    with torch.no_grad():

        for batch in dataloader:

            # on envoie les données sur le bon device
            batch = {k: v.to(device) for k, v in batch.items()}

            # passage dans le modèle
            outputs = model(**batch)

            # on récupère la classe prédite
            preds = torch.argmax(outputs.logits, dim=1)

            # on compte les prédictions correctes
            correct += (preds == batch["labels"]).sum().item()

            # nombre total d'exemples
            total += batch["labels"].size(0)

    # on retourne l'accuracy
    return correct / total


def train():

    # on utilise GPU si disponible sinon CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # chargement du tokenizer associé au modèle BERT
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # chargement du modèle de classification avec 2 classes
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2
    )

    # on envoie le modèle sur le device choisi
    model.to(device)

    # création des datasets d'entraînement et de validation
    train_dataset = InsertDataset(TRAIN_FILE, tokenizer)
    dev_dataset = InsertDataset(DEV_FILE, tokenizer)

    # DataLoader permet de charger les données par batch
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    dev_loader = DataLoader(dev_dataset, batch_size=BATCH_SIZE)

    # optimiseur utilisé pour mettre à jour les poids du modèle
    optimizer = AdamW(model.parameters(), lr=LR)

    # boucle d'entraînement sur plusieurs epochs
    for epoch in range(EPOCHS):

        # mode entraînement
        model.train()

        # tqdm permet d'afficher une barre de progression
        loop = tqdm(train_loader)

        for batch in loop:

            # on envoie les données sur le GPU ou CPU
            batch = {k: v.to(device) for k, v in batch.items()}

            # passage dans le modèle
            outputs = model(**batch)

            # calcul de la loss
            loss = outputs.loss

            # backpropagation
            loss.backward()

            # mise à jour des poids
            optimizer.step()

            # on remet les gradients à zéro
            optimizer.zero_grad()

            # affichage de l'epoch et de la loss dans la barre de progression
            loop.set_description(f"Epoch {epoch}")
            loop.set_postfix(loss=loss.item())

        # après chaque epoch on évalue sur le jeu de validation
        acc = evaluate(model, dev_loader, device)

        print("Validation accuracy:", acc)

    # sauvegarde du modèle entraîné
    model.save_pretrained("model")

    # sauvegarde du tokenizer
    tokenizer.save_pretrained("model")


# point d'entrée du script
if __name__ == "__main__":
    train()