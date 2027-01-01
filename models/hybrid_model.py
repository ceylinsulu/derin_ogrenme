
import torch
import torch.nn as nn


# =========================================================
# 1. FEATURE ATTENTION
# =========================================================

class FeatureAttention(nn.Module):

    def __init__(self, embedding_dim, attention_dim):

        super().__init__()

        self.attention = nn.Sequential(
            nn.Linear(embedding_dim, attention_dim),
            nn.Tanh(),
            nn.Linear(attention_dim, 1)
        )

    def forward(self, X):

        # Her özellik için attention skoru hesapla
        scores = self.attention(X)

        # Özellikler arasında ağırlıkları normalize et
        weights = torch.softmax(scores, dim=1)

        # Özellikleri attention ağırlıklarıyla çarp
        weighted_X = X * weights * X.size(1)

        return weighted_X, weights.squeeze(-1)


# =========================================================
# 2. CROSS NETWORK KATMANI
# =========================================================

class CrossLayer(nn.Module):

    def __init__(self, input_dim):

        super().__init__()

        self.weight = nn.Linear(
            input_dim,
            1,
            bias=False
        )

        self.bias = nn.Parameter(
            torch.zeros(input_dim)
        )

    def forward(self, X0, X):

        # Çapraz özellik etkileşimleri
        interaction = X0 * self.weight(X)

        # Residual bağlantı
        output = interaction + self.bias + X

        return output


# =========================================================
# 3. HİBRİT MODEL
# =========================================================

class HybridModel(nn.Module):

    def __init__(
        self,
        category_sizes,
        num_features,
        embedding_dim=16,
        attention_dim=32,
        hidden_dims=(256, 128, 64),
        num_cross_layers=3,
        fusion_dim=128,
        dropout=0.3,
        activation="ReLU",
        batch_norm=True
    ):

        super().__init__()

        self.num_features = num_features
        self.embedding_dim = embedding_dim

        # -------------------------------------------------
        # A. Kategorik özelliklerin embedding katmanları
        # -------------------------------------------------

        self.embeddings = nn.ModuleList([
            nn.Embedding(
                num_embeddings=size,
                embedding_dim=embedding_dim,
                padding_idx=0
            )
            for size in category_sizes
        ])

        # -------------------------------------------------
        # B. Sayısal özelliklerin vektörel gösterimi
        # -------------------------------------------------

        self.num_weight = nn.Parameter(
            torch.empty(num_features, embedding_dim)
        )

        self.num_bias = nn.Parameter(
            torch.zeros(num_features, embedding_dim)
        )

        nn.init.xavier_uniform_(self.num_weight)

        # Toplam özellik ve giriş boyutu
        total_features = len(category_sizes) + num_features

        input_dim = total_features * embedding_dim

        # -------------------------------------------------
        # C. Feature Attention mekanizması
        # -------------------------------------------------

        self.feature_attention = FeatureAttention(
            embedding_dim=embedding_dim,
            attention_dim=attention_dim
        )

        # -------------------------------------------------
        # D. Aktivasyon fonksiyonları
        # -------------------------------------------------

        activations = {
            "ReLU": nn.ReLU,
            "LeakyReLU": nn.LeakyReLU,
            "GELU": nn.GELU,
            "SiLU": nn.SiLU
        }

        # -------------------------------------------------
        # E. MLP dalı
        # -------------------------------------------------

        mlp_layers = []

        current_dim = input_dim

        for hidden_dim in hidden_dims:

            mlp_layers.append(
                nn.Linear(current_dim, hidden_dim)
            )

            if batch_norm:
                mlp_layers.append(
                    nn.BatchNorm1d(hidden_dim)
                )

            mlp_layers.append(
                activations[activation]()
            )

            mlp_layers.append(
                nn.Dropout(dropout)
            )

            current_dim = hidden_dim

        self.mlp_branch = nn.Sequential(*mlp_layers)

        # -------------------------------------------------
        # F. Cross Network dalı
        # -------------------------------------------------

        self.cross_layers = nn.ModuleList([
            CrossLayer(input_dim)
            for _ in range(num_cross_layers)
        ])

        # -------------------------------------------------
        # G. Fusion katmanı
        # -------------------------------------------------

        combined_dim = hidden_dims[-1] + input_dim

        fusion_layers = [
            nn.Linear(combined_dim, fusion_dim)
        ]

        if batch_norm:
            fusion_layers.append(
                nn.BatchNorm1d(fusion_dim)
            )

        fusion_layers.extend([
            activations[activation](),
            nn.Dropout(dropout)
        ])

        self.fusion = nn.Sequential(*fusion_layers)

        # -------------------------------------------------
        # H. Regresyon çıkışı
        # -------------------------------------------------

        self.output_layer = nn.Linear(fusion_dim, 1)

    # =====================================================
    # İLERİ YAYILIM
    # =====================================================

    def forward(self, X_cat, X_num, return_attention=False):

        # 1. Kategorik özellikleri embedding'e dönüştür
        cat_embeddings = torch.stack([
            embedding(X_cat[:, i])
            for i, embedding in enumerate(self.embeddings)
        ], dim=1)

        # 2. Sayısal özellikleri vektöre dönüştür
        num_embeddings = (
            X_num.unsqueeze(-1) * self.num_weight
            + self.num_bias
        )

        # 3. Tüm özellikleri birleştir
        features = torch.cat(
            [cat_embeddings, num_embeddings],
            dim=1
        )

        # 4. MLP dalı
        mlp_input = features.flatten(start_dim=1)

        mlp_output = self.mlp_branch(mlp_input)

        # 5. Attention mekanizması
        weighted_features, attention_weights = (
            self.feature_attention(features)
        )

        # 6. Cross Network dalı
        X0 = weighted_features.flatten(start_dim=1)

        cross_output = X0

        for cross_layer in self.cross_layers:

            cross_output = cross_layer(
                X0,
                cross_output
            )

        # 7. İki ağın çıktılarını birleştir
        combined = torch.cat(
            [mlp_output, cross_output],
            dim=1
        )

        # 8. Fusion katmanı
        fused = self.fusion(combined)

        # 9. Nihai DRS tahmini
        prediction = self.output_layer(fused).squeeze(-1)

        # 10. İstenirse attention ağırlıklarını döndür
        if return_attention:

            return prediction, attention_weights

        return prediction
