
import torch
import torch.nn as nn


class LinearRegressionModel(nn.Module):

    def __init__(self, category_sizes, num_features):

        super().__init__()

        # Kategorik değişkenlerin doğrusal ağırlıkları
        self.embeddings = nn.ModuleList([
            nn.Embedding(
                num_embeddings=size,
                embedding_dim=1,
                padding_idx=0
            )
            for size in category_sizes
        ])

        # Sayısal değişkenler için doğrusal katman
        self.linear = nn.Linear(num_features, 1)

        # Başlangıç ağırlıkları
        for embedding in self.embeddings:
            nn.init.zeros_(embedding.weight)

    def forward(self, X_cat, X_num):

        # Kategorik özelliklerin katkısı
        cat_output = sum(
            embedding(X_cat[:, i])
            for i, embedding in enumerate(self.embeddings)
        )

        # Sayısal özelliklerin katkısı
        num_output = self.linear(X_num)

        # Nihai tahmin
        output = cat_output + num_output

        return output.squeeze(1)
