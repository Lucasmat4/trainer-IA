# trainer-IA — Gol x Uno com transfer learning

Classificador de imagens que distingue dois modelos de carro, **VW Gol** e **Fiat Uno**,
usando *transfer learning* com a VGG16 pré-treinada na ImageNet.

O notebook [`notebooks/transfer-learning.ipynb`](notebooks/transfer-learning.ipynb) parte de
um modelo já estruturado para aprendizado, mas em vez do conjunto de imagens sugerido na aula
usa fotos de dois modelos específicos de carro. Ele treina duas redes para comparação:

1. uma rede convolucional pequena treinada do zero, como linha de base;
2. a VGG16 congelada com uma nova camada softmax no final (transfer learning).

## Dataset

As imagens **não** estão versionadas neste repositório. A estrutura esperada é uma pasta por
classe, sem subpastas aninhadas:

```
/content/imagens/golxuno/
├── gol/
│   ├── ...jpg
└── uno/
    └── ...jpg
```

No Colab, faça o upload das imagens para `/content/imagens/golxuno`, ou defina a variável de
ambiente `DATA_URL` apontando para um `.tar.gz` com essa mesma estrutura — a primeira célula
de código faz o download e a extração.

Subpastas aninhadas e pastas ocultas (`.ipynb_checkpoints`) são ignoradas de propósito: se
fossem lidas, virariam classes extras e a mesma imagem entraria no treino com um rótulo e no
teste com outro.

## Como executar

- **Colab (recomendado, com GPU):** abra o notebook pelo badge
  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lucasmat4/trainer-IA/blob/main/notebooks/transfer-learning.ipynb)
  e rode `Ambiente de execução → Reiniciar e executar tudo`.
- **Local:** `pip install -r requirements.txt` e depois `jupyter notebook notebooks/transfer-learning.ipynb`.

Sempre execute as células na ordem, de cima para baixo — executá-las fora de ordem reaproveita
modelos já treinados e produz resultados que não se reproduzem.

## Resultados

O conjunto de imagens é pequeno (algumas dezenas por classe), o suficiente para entender como o
modelo funciona e executar alguns testes, mas não para medir acurácia com precisão: com poucas
imagens de teste, um único acerto ou erro muda a acurácia em vários pontos percentuais. Por isso
o notebook imprime, além da acurácia, a contagem bruta de acertos, a matriz de confusão e o
relatório por classe — assim fica visível quando o modelo apenas escolhe sempre a classe
majoritária.

Como esperado, o transfer learning com a VGG16 supera a rede treinada do zero, que praticamente
não passa da linha de base de 50% em duas classes.

## Próximos passos

- Aumentar o banco de imagens e diversificar os modelos de carro usados no treinamento.
- Data augmentation (espelhamento, rotações e zooms pequenos, variação de iluminação).
- Usar `VGG16(include_top=False)` com `GlobalAveragePooling2D` para uma cabeça bem mais leve.
- Fine-tuning do último bloco convolucional com learning rate baixo, depois que a nova camada
  convergir.
