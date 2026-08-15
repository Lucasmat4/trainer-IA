usando um modelo ja estruturado para aprendizado foi utilizado um conjunto de imagens diferentes das sugeridas na aula 
aonde eu optei por usar imagens de 2  carros especificos gol e uno 
nao foi um grande conjunto de imagens mas o suficiente para entender como o modelo funciona e pra executar alguns testes
fica de dica para almentar o banco de dados e a difercificação de modelos de carros para o treinamento 

## Pacote `trainer_ia`

A lógica de dados do notebook (listagem de categorias, busca de imagens, split
train/val/test, normalização, one-hot e pré-processamento de imagem) fica em
`trainer_ia/`, para poder ser testada fora do Colab.

Instalação e testes:

    pip install -e ".[test]"
    pytest

