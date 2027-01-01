
import torch
import torch.nn as nn


class MLPModel(nn.Module):

    def __init__(
        self,
        category_sizes,
        num_features,
        embedding_dim=16,
        hidden_dims=(256, 128, 64),
        dropout=0.3,
        activation="ReLU",
        batch_norm=True
    ):

        super().__init__()

        # 1. Kategorik özellikler için embedding katmanları
        self.embeddings = nn.ModuleList([
            nn.Embedding(
                num_embeddings=size,
                embedding_dim=embedding_dim,
                padding_idx=0
            )
            for size in category_sizes
        ])

        # 2. Toplam giriş boyutu
        input_dim = (
            len(category_sizes) * embedding_dim
            + num_features
        )

        # 3. Aktivasyon fonksiyonları
        activations = {
            "ReLU": nn.ReLU,
            "LeakyReLU": nn.LeakyReLU,
            "GELU": nn.GELU,
            "SiLU": nn.SiLU
        }

        # 4. Gizli katmanların oluşturulması
        layers = []

        for hidden_dim in hidden_dims:

            layers.append(
                nn.Linear(input_dim, hidden_dim)
            )

            if batch_norm:
                layers.append(
                    nn.BatchNorm1d(hidden_dim)
                )

            layers.append(activations[activation]())

            layers.append(nn.Dropout(dropout))

            input_dim = hidden_dim

        # 5. Regresyon çıkış katmanı
        layers.append(nn.Linear(input_dim, 1))

        self.network = nn.Sequential(*layers)

    def forward(self, X_cat, X_num):

        # Kategorik özellikleri embedding vektörlerine dönüştür
        embeddings = [
            embedding(X_cat[:, i])
            for i, embedding in enumerate(self.embeddings)
        ]

        # Embedding vektörlerini birleştir
        X_emb = torch.cat(embeddings, dim=1)

        # Kategorik ve sayısal özellikleri birleştir
        X = torch.cat([X_emb, X_num], dim=1)

        # Sinir ağından geçir
        output = self.network(X)

        return output.squeeze(1)
