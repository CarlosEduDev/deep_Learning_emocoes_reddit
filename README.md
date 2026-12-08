# Classificação Granular de Emoções em Português (BERTimbau vs. Baselines)

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/Hugging_Face-Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML_Baselines-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google_Colab-GPU_T4-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)

**Pipeline experimental de Processamento de Linguagem Natural (PLN) para reconhecimento multiclasse de 28 emoções em textos em português utilizando o modelo Transformer BERTimbau.**

</div>

> **Contexto Acadêmico:** Notebook experimental desenvolvido para o **VI Seminários em Inteligência Artificial** da Universidade Federal de Rondônia (**UNIR**), utilizando o dataset **GoEmotions** adaptado para o português brasileiro (`goemotions_1_pt.csv`).

---

## Sobre o Experimento

Este repositório contém o notebook desenvolvido no **Google Colab** responsável por todo o ciclo de ciência de dados e aprendizado de máquina do projeto:

1. **Saneamento e Prevenção de Data Leakage:**
   - Carregamento da base `goemotions_1_pt.csv` (11.208 registros brutos).
   - Filtragem de exemplos marcados como incertos (`example_very_unclear == False`).
   - Seleção exclusiva de registros monorrótulo (exatamente 1 emoção atribuída) para modelagem multiclasse.
   - Deduplicação por identificador único (`id`), resultando em **9.085 exemplos limpos**.
2. **Particionamento Estratificado:**
   - Divisão proporcional preservando a distribuição das 28 classes: **Treino (70% — 6.359 textos)**, **Validação (15% — 1.363 textos)** e **Teste (15% — 1.363 textos)**.
3. **Benchmark Comparativo (3 Abordagens):**
   - **Multinomial Naive Bayes:** Baseline probabilístico com suavização `alpha = 0.5` sobre matriz TF-IDF (10.000 *features*, unigramas e bigramas).
   - **MLP (Multilayer Perceptron):** Rede neural densa (camada oculta de 128 neurônios, ativação `ReLU` e *early stopping*) sobre matriz TF-IDF.
   - **BERTimbau (`neuralmind/bert-base-portuguese-cased`):** *Fine-tuning* supervisionado por 3 épocas (`learning_rate = 2e-5`, `batch_size = 32`, `max_length = 128`, precisão mista `FP16` em GPU T4).
4. **Avaliação e Exportação de Artefatos:**
   - Geração de relatório detalhado por classe (`classification_report`), matriz de confusão das 10 emoções mais frequentes e função de inferência Top-K.
   - Serialização dos pesos do BERTimbau, tokenizador, vetorizador TF-IDF e modelos clássicos (`.joblib`) para integração com aplicação web.

---

## Resultados Experimentais

Devido ao forte desbalanceamento natural das 28 emoções (onde `neutral` representa a classe majoritária), o **Macro-F1** foi adotado como métrica principal por atribuir peso igual tanto às classes frequentes quanto às minoritárias:

| Modelo | Representação / Arquitetura | Acurácia (Val.) | Macro-F1 (Val.) | Tempo de Treino |
| :--- | :--- | :---: | :---: | :---: |
| **BERTimbau** | Transformer pré-treinado (`neuralmind/bert-base-portuguese-cased`) | **39,25%** | **0,1235** | 169,74s (GPU T4) |
| **MLP** | Rede Neural Densa (128 neurônios) + TF-IDF (1-2 n-gramas) | 36,32% | 0,0798 | 29,00s (CPU) |
| **Naive Bayes** | Multinomial Naive Bayes (`alpha=0.5`) + TF-IDF (1-2 n-gramas) | 33,82% | 0,0415 | 0,01s (CPU) |

### Desempenho Oficial no Conjunto de Teste (BERTimbau — 1.363 amostras inéditas)
- **Acurácia no Teste:** `38,88%`
- **Macro-F1 no Teste:** `0,1242`
- **Destaques por classe (F1-score):** `gratitude` (**0,622**), `love` (**0,581**), `neutral` (**0,545**), `admiration` (**0,446**) e `curiosity` (**0,319**).

---

## Exemplos de Inferência (Top-3 Probabilidades)

Resultados gerados pela função `classificar_emocao()` sobre frases inéditas em português:

| Frase de Entrada | 1ª Previsão | 2ª Previsão | 3ª Previsão |
| :--- | :--- | :--- | :--- |
| *"Muito obrigado pela ajuda, você salvou o meu projeto!"* | `gratitude` (82,0%) | `admiration` (1,3%) | `relief` (1,2%) |
| *"Não acredito que o código deu erro bem na hora de apresentar."* | `neutral` (28,3%) | `disapproval` (14,9%) | `approval` (7,7%) |
| *"Que notícia maravilhosa, estou muito feliz por você!"* | `admiration` (18,4%) | `love` (16,7%) | `gratitude` (12,3%) |
| *"Eu admiro muito uma certa professora, pois a didatica dela é incrível"* | `admiration` (36,3%) | `love` (20,4%) | `joy` (4,7%) |

---

## Como Reproduzir

1. Abra o notebook (`.ipynb`) deste repositório diretamente no **Google Colab** (recomendado ativar o ambiente de execução com **GPU T4** em `Ambiente de execução > Alterar o tipo de ambiente de execução`).
2. Faça o upload do arquivo `goemotions_1_pt.csv` para o ambiente do Colab.
3. Execute as células sequencialmente para treinar os modelos, visualizar os gráficos de avaliação e exportar os artefatos salvos para o Google Drive (`modelo_salvo/`).

### Dependências Principais
```text
pandas
numpy
scikit-learn
torch
transformers
datasets
seaborn
matplotlib
joblib
