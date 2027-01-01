
import torch
import torch.nn as nn


class FactorizationMachine(nn.Module):

    def __init__(self, category_sizes, num_features, embedding_dim=16):

        super().__init__()

        # 1. Kategorik özelliklerin doğrusal etkileri
        self.linear_embeddings = nn.ModuleList([
            nn.Embedding(size, 1, padding_idx=0)
            for size in category_sizes
        ])

        # 2. Sayısal özelliklerin doğrusal etkileri
        self.linear = nn.Linear(num_features, 1)

        # 3. Kategorik özelliklerin etkileşim vektörleri
        self.cat_embeddings = nn.ModuleList([
            nn.Embedding(size, embedding_dim, padding_idx=0)
            for size in category_sizes
        ])

        # 4. Sayısal özelliklerin etkileşim vektörleri
        self.num_embeddings = nn.Parameter(
            torch.empty(num_features, embedding_dim)
        )

        self.initialize_weights()

    def initialize_weights(self):

        # Doğrusal ağırlıkların başlangıç değerleri
        for embedding in self.linear_embeddings:
            nn.init.zeros_(embedding.weight)

        # Etkileşim ağırlıklarının başlangıç değerleri
        for embedding in self.cat_embeddings:
            nn.init.normal_(
                embedding.weight[1:],
                mean=0,
                std=0.01
            )

        nn.init.normal_(
            self.num_embeddings,
            mean=0,
            std=0.01
        )

    def forward(self, X_cat, X_num):

        # Doğrusal bileşen
        cat_linear = sum(
            embedding(X_cat[:, i])
            for i, embedding in enumerate(self.linear_embeddings)
        )

        num_linear = self.linear(X_num)

        linear_output = cat_linear + num_linear

        # Kategorik embedding vektörleri
        cat_vectors = torch.stack([
            embedding(X_cat[:, i])
            for i, embedding in enumerate(self.cat_embeddings)
        ], dim=1)

        # Sayısal özelliklerin embedding vektörleri
        num_vectors = X_num.unsqueeze(-1) * self.num_embeddings

        # Bütün özellikleri birleştir
        vectors = torch.cat(
            [cat_vectors, num_vectors],
            dim=1
        )

        # Factorization Machine etkileşim hesabı
        sum_square = vectors.sum(dim=1).pow(2)

        square_sum = vectors.pow(2).sum(dim=1)

        interaction = 0.5 * (sum_square - square_sum)

        interaction = interaction.sum(dim=1, keepdim=True)

        # Nihai tahmin
        output = linear_output + interaction

        return output.squeeze(1)
