import torch
import numpy as np
from torch import nn


class BaselineDNN(nn.Module):
    """
    1. We embed the words in the input texts using an embedding layer
    2. We compute the min, mean, max of the word embeddings in each sample
       and use it as the feature representation of the sequence.
    4. We project with a linear layer the representation
       to the number of classes.ngth)
    """

    def __init__(self, output_size, embeddings, trainable_emb=False):
        """

        Args:
            output_size(int): the number of classes
            embeddings(bool):  the 2D matrix with the pretrained embeddings
            trainable_emb(bool): train (finetune) or freeze the weights
                the embedding layer
        """

        super(BaselineDNN, self).__init__()

        num_embeddings, emb_dim = embeddings.shape

        # 1 - define the embedding layer
        self.embedding = nn.Embedding(num_embeddings, emb_dim, padding_idx=0)

        # 2 - initialize the weights of our Embedding layer
        # from the pretrained word embeddings
        self.embedding.weight.data.copy_(torch.tensor(embeddings, dtype=torch.float32))

        # 3 - define if the embedding layer will be frozen or finetuned
        self.embedding.weight.requires_grad = trainable_emb

        # 4 - define a non-linear transformation of the representations
        hidden_dim = 64

        # mean||max concatenation -> 2*emb_dim input
        self.linear1 = nn.Linear(2 * emb_dim, hidden_dim)
        
        # 5 - define the final Linear layer which maps
        # the representations to the classes
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(hidden_dim, output_size)

    def forward(self, x, lengths):
        """
        This is the heart of the model.
        This function, defines how the data passes through the network.

        Returns: the logits for each class

        """

        # 1 - embed the words, using the embedding layer
        embeddings = self.embedding(x)

        # 2 - construct a sentence representation out of the word embeddings
        # Q1.1: u = [mean(E) || max(E)]
        mean_pooling = torch.sum(embeddings, dim=1) / lengths.view(-1, 1).float()
        max_pooling, _ = torch.max(embeddings, dim=1)
        representations = torch.cat([mean_pooling, max_pooling], dim=1)  # [batch, 2*emb_dim]

        # 3 - transform the representations to new ones.
        representations = self.linear1(representations)
        representations = self.relu(representations)

        # 4 - project the representations to classes using a linear layer
        logits = self.linear2(representations)

        return logits


class LSTM(nn.Module):
    def __init__(self, output_size, embeddings, trainable_emb=False, bidirectional=False):

        super(LSTM, self).__init__()
        self.hidden_size = 100
        self.num_layers = 1
        self.bidirectional = bidirectional

        self.representation_size = 2 * \
            self.hidden_size if self.bidirectional else self.hidden_size

        embeddings = np.array(embeddings)
        num_embeddings, dim = embeddings.shape

        self.embeddings = nn.Embedding(num_embeddings, dim)
        self.output_size = output_size

        self.lstm = nn.LSTM(dim, hidden_size=self.hidden_size,
                            num_layers=self.num_layers, bidirectional=self.bidirectional)

        if not trainable_emb:
            self.embeddings = self.embeddings.from_pretrained(
                torch.Tensor(embeddings), freeze=True)

        self.linear = nn.Linear(self.representation_size, output_size)

    def forward(self, x, lengths):
        batch_size, max_length = x.shape
        embeddings = self.embeddings(x)
        X = torch.nn.utils.rnn.pack_padded_sequence(
            embeddings, lengths.cpu(), batch_first=True, enforce_sorted=False)

        ht, _ = self.lstm(X)

        # ht is batch_size x max(lengths) x hidden_dim
        ht, _ = torch.nn.utils.rnn.pad_packed_sequence(ht, batch_first=True)

        # pick the output of the lstm corresponding to the last word
        # TODO: Main-Lab-Q2.2 (Hint: take actual lengths into consideration)
        last_word_indices = lengths - 1
        representations = ht[torch.arange(batch_size, device=ht.device), last_word_indices, :]
        logits = self.linear(representations)

        return logits
