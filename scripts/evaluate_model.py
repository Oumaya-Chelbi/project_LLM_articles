import json
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Chemin vers le fichier de test (chaque ligne contient un exemple en JSON)
TEST_FILE = "dataset_prêt_utilisation/test_pairs.jsonl"

# Dossier où le modèle entraîné a été sauvegardé
MODEL_PATH = "model"

# Longueur maximale des séquences de tokens pour le modèle
MAX_LEN = 512

# Nombre d'exemples traités en même temps pendant l'évaluation
BATCH_SIZE = 8


# On crée une classe Dataset personnalisée pour charger nos données
class InsertDataset(Dataset):

    def __init__(self, file, tokenizer):

        # Liste qui va contenir tous les exemples du fichier
        self.examples = []

        # On garde le tokenizer pour transformer le texte en tokens
        self.tokenizer = tokenizer

        # On lit le fichier ligne par ligne
        with open(file) as f:
            for line in f:
                # Chaque ligne est un objet JSON que l'on ajoute à la liste
                self.examples.append(json.loads(line))

    def __len__(self):
        # Cette fonction retourne le nombre total d'exemples
        return len(self.examples)

    def __getitem__(self, idx):

        # On récupère un exemple spécifique
        ex = self.examples[idx]

        # On construit le texte final en concaténant :
        # le contexte précédent, la phrase à insérer, et le contexte suivant
        # [SEP] sert de séparateur pour que le modèle distingue les parties
        text = (
            ex["prev"]
            + " [SEP] "
            + ex["insert"]
            + " [SEP] "
            + ex["next"]
        )

        # On tokenise le texte pour le transformer en entrées compréhensibles par le modèle
        encoding = self.tokenizer(
            text,
            truncation=True,           # coupe si le texte est trop long
            padding="max_length",      # ajoute du padding pour atteindre MAX_LEN
            max_length=MAX_LEN,
            return_tensors="pt"        # retourne des tenseurs PyTorch
        )

        # On enlève la dimension supplémentaire créée par le tokenizer
        item = {k: v.squeeze() for k, v in encoding.items()}

        # On ajoute le label (0 ou 1) associé à cet exemple
        item["labels"] = torch.tensor(ex["label"])

        return item


# On choisit automatiquement GPU si disponible, sinon CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# On charge le tokenizer du modèle sauvegardé
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

# On charge le modèle de classification entraîné
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

# On envoie le modèle sur le device choisi (CPU ou GPU)
model.to(device)

# Mode évaluation (désactive dropout etc.)
model.eval()

# Création du dataset avec nos données de test
dataset = InsertDataset(TEST_FILE, tokenizer)

# DataLoader permet de charger les données par batch
loader = DataLoader(dataset, batch_size=BATCH_SIZE)

# Variables pour calculer l'accuracy
correct = 0
total = 0


# On désactive le calcul des gradients car on est en phase de test
with torch.no_grad():

    # On parcourt les données batch par batch
    for batch in loader:

        # On envoie toutes les entrées du batch sur le bon device
        batch = {k: v.to(device) for k, v in batch.items()}

        # On fait passer les données dans le modèle
        outputs = model(**batch)

        # On prend la classe avec le score le plus élevé
        preds = torch.argmax(outputs.logits, dim=1)

        # On compte combien de prédictions sont correctes
        correct += (preds == batch["labels"]).sum().item()

        # On ajoute le nombre total d'exemples traités
        total += batch["labels"].size(0)

# On affiche l'accuracy finale sur le dataset de test
print("Test accuracy:", correct / total)