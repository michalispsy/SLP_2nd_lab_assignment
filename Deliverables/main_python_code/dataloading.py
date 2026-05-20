import torch
from torch.utils.data import Dataset
from tqdm import tqdm
from nltk.tokenize import TweetTokenizer

class SentenceDataset(Dataset):
    """
    Our custom PyTorch Dataset, for preparing strings of text (sentences)
    What we have to do is to implement the 2 abstract methods:

        - __len__(self): in order to let the DataLoader know the size
            of our dataset and to perform batching, shuffling and so on...

        - __getitem__(self, index): we have to return the properly
            processed data-item from our dataset with a given index
    """

    def __init__(self, X, y, word2idx):
        """
        In the initialization of the dataset we will have to assign the
        input values to the corresponding class attributes
        and preprocess the text samples

        -Store all meaningful arguments to the constructor here for debugging
         and for usage in other methods
        -Do most of the heavy-lifting like preprocessing the dataset here


        Args:
            X (list): List of training samples
            y (list): List of training labels
            word2idx (dict): a dictionary which maps words to indexes
        """

        self.data = []
        self.labels = y
        self.word2idx = word2idx

        unk_idx = self.word2idx.get("<unk>", 1)
        tokenizer = TweetTokenizer(preserve_case=False, reduce_len=True)

        for sentence in X:
            tokens = tokenizer.tokenize(sentence)
            indices = [self.word2idx.get(token, unk_idx) for token in tokens]
            self.data.append(indices)
        

        # EX2: εκτυπωση πρωτων 10 δειγματων
        print("\n--- Ζητούμενο 2: Πρώτα 10 Tokenized Δείγματα ---")
        for i in range(min(10, len(X))):
            print(f"\nΔείγμα {i+1}:")
            print(f"Αρχικό κείμενο: {X[i]}")
            print(f"Tokens (IDs): {self.data[i]}")
        print("--------------------------------------------------\n")

    def __len__(self):
        """
        Must return the length of the dataset, so the dataloader can know
        how to split it into batches

        Returns:
            (int): the length of the dataset
        """

        return len(self.data)

    def __getitem__(self, index):
        """
        Returns the _transformed_ item from the dataset

        Args:
            index (int):

        Returns:
            (tuple):
                * example (ndarray): vector representation of a training example
                * label (int): the class label
                * length (int): the length (tokens) of the sentence

        Examples:
            For an `index` where:
            ::
                self.data[index] = ['this', 'is', 'really', 'simple']
                self.target[index] = "neutral"

            the function will have to return something like:
            ::
                example = [  533  3908  1387   649   0     0     0     0]
                label = 1
                length = 4
        """

        # EX3 - truncate/pad σε σταθερο μηκος
        MAX_LEN = 50

        sequence = self.data[index]
        label = self.labels[index]

        length = min(len(sequence), MAX_LEN)
        
        if len(sequence) >= MAX_LEN:
            example = sequence[:MAX_LEN]
        else:
            example = sequence + [0] * (MAX_LEN - len(sequence))
            
        example_tensor = torch.tensor(example, dtype=torch.long)
        label_tensor = torch.tensor(label, dtype=torch.long)
        length_tensor = torch.tensor(length, dtype=torch.long)

        return example_tensor, label_tensor, length_tensor