<a href="https://giufalcao.vercel.app">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.png">
  <img src="assets/banner-light.png" alt="Giulia Falcão, Senior Machine Learning Engineer" width="100%">
</picture>
</a>

# br-tax-rag

[English](README.md) · **Português**

**De uma linha de base simples a um sistema medido:** um sistema de RAG que responde perguntas sobre o Imposto de Renda da Pessoa Física e cita a lei, feito sobre a [BR-TaxQA-R](https://huggingface.co/datasets/unicamp-dl/BR-TaxQA-R), da Unicamp.

"Medido" quer dizer: a avaliação foi escrita antes do sistema, cada mudança teve a hipótese registrada no git antes, há um controle, e o conjunto de teste só foi aberto para a linha de base e para o sistema final. **Isto não é um produto e nada aqui é orientação tributária.** O sistema ainda erra muitas respostas. Esta é a versão 2. A [versão 1](https://github.com/giufalcao/br-tax-rag/releases/tag/v1) é uma release congelada. O que falta está em [Limites e próximos passos](#limites-e-próximos-passos).

Feito por [Giulia Falcão](https://giufalcao.vercel.app), Senior ML Engineer.

## O que eu fiz, em resumo

- **Escrevi a avaliação primeiro.** As notas vêm de regras, então as mesmas respostas sempre geram o mesmo relatório.
- **Descobri que a base pública estava incompleta**, passei para uma reconstruída e medi de novo do zero.
- **Detectei respostas vazadas.** Alguns pareceres da base transcrevem o manual de onde vieram as perguntas. Essas respostas ficam fora da nota principal.
- **Localizei o limite antes de otimizar.** Entregando os artigos citados ao modelo, o F1 de citação de artigo foi de 0,37 para 0,58, então valia trabalhar na busca.
- **Rejeitei minhas próprias hipóteses** quando os números não se sustentaram, e não afirmei um ganho que o teste não mostrava.
- **Mantive custo e reprodução sob controle:** US$ 1,89 de API no projeto inteiro, dados fixados por versão e imagens Docker para os testes e para o sistema real.

## Sumário

1. [O problema](#o-problema)
2. [Desenho do sistema](#desenho-do-sistema)
3. [Avaliação](#avaliação)
4. [Resultados](#resultados)
5. [Da linha de base até hoje](#da-linha-de-base-até-hoje)
6. [Análise exploratória do corpus](#análise-exploratória-do-corpus)
7. [Decisões](#decisões)
8. [Limites e próximos passos](#limites-e-próximos-passos)
9. [Como rodar](#como-rodar)
10. [Dados e licença](#dados-e-licença)

## O problema

Alguém pergunta, em português do dia a dia, se pode deduzir uma despesa. O sistema precisa responder e citar a lei e o artigo por trás da resposta. Uma resposta fluente não basta. Tem que chegar à lei certa, ao artigo certo e ao número certo. Se errar, a pessoa deduz o que não pode, ou paga mais imposto do que devia.

A base tem 715 perguntas reais, cada uma com uma resposta de referência e suas fontes legais, e 461 textos legais (453 na base reconstruída da versão 2). Separei as perguntas em 501 para desenvolvimento e 214 para teste.

Métrica principal: **F1 de citação de artigo**, que equilibra citar todos os artigos necessários e citar só os necessários. O máximo é 1,0. As notas vêm de regras, não de um modelo.

## Desenho do sistema

![Base, trechos, busca híbrida, reranking, resposta, e como a resposta é medida](assets/architecture.svg)

As restrições: uma pessoa, um notebook, US$ 5 de API, textos legais em português e respostas que precisam apontar um artigo.

São dois caminhos. A **indexação** roda uma vez: baixar numa versão fixa, cortar os documentos, gerar os embeddings, salvar. A **resposta** roda a cada pergunta: buscar, reordenar, montar um contexto de 2.478 tokens, chamar o modelo, ler as citações.

| Componente | O que uso | Por quê | O que não usei, e por quê |
|---|---|---|---|
| Trechos | um artigo cada, com a lei escrita nele | a resposta precisa citar um artigo | parágrafos e incisos como trechos: mesma nota, quase três vezes mais trechos |
| Embeddings | `BAAI/bge-m3`, local | multilíngue, sem custo por chamada, versão fixa | embedding hospedado: uma conta a cada experimento |
| Palavras-chave | BM25, juntado por posição no ranking | número de lei e termo jurídico são palavras exatas | busca híbrida sem reranking: não passou na regra |
| Vetores | um array NumPy, busca exata | 20.816 trechos ocupam 85 MB | banco vetorial: nada aqui precisa ainda |
| Reranker | `BAAI/bge-reranker-v2-m3`, local | o texto certo estava entre os candidatos, mal ordenado | 50 candidatos: mais lento, sem ganho claro no que o modelo lê |
| Gerador | `gpt-6-luna`, saída estruturada | cerca de US$ 0,0004 por resposta | um modelo maior: não testado |
| Travas | teto de gasto, cache de respostas, teste atrás de uma opção | repetir não custa duas vezes, e o teste não abre por acidente | |

Indexar leva uns 21 minutos num notebook Apple Silicon. Na versão 1, a busca levava 2,3 s por pergunta e a geração, cerca de 1,5 s.

**O que este desenho não tem, e produção precisaria:** um serviço na frente, monitoramento do que as pessoas perguntam, um jeito de atualizar a base quando uma lei muda, uma checagem que recuse quando as fontes não sustentam a resposta e uma pessoa revisando. Não construí nem medi nada disso.

<details>
<summary>Módulos</summary>

| Módulo em `src/br_tax_rag/` | Responsabilidade |
|---|---|
| `download.py`, `data.py`, `split.py` | baixar a base numa revisão fixa, carregar e separar as perguntas |
| `chunking.py`, `articles.py` | os trechos e os artigos que cada um contém |
| `embed.py`, `index.py`, `bm25.py`, `rerank.py`, `retrieve.py` | busca |
| `generate.py`, `llm.py` | a resposta, o cache e o teto de gasto |
| `metrics/`, `normalize.py`, `report.py`, `compare.py` | notas e comparação pareada entre duas rodadas |
| `errors.py`, `reading.py` | taxonomia e leitura de erros |
| `cli.py`, `predictions.py` | linha de comando e o formato do arquivo de respostas |

</details>

## Avaliação

Qualquer sistema escreve uma linha JSON por pergunta. A avaliação lê esse arquivo e o gabarito. Ela não chama modelo nenhum, então o mesmo arquivo sempre gera o mesmo relatório.

| Pergunta | Métrica |
|---|---|
| A busca achou a lei e o artigo certos? | recall, hit, precisão e nDCG em 5, 10 e 20, e MRR |
| A resposta citou? | precisão, recall e F1 |
| Os valores, percentuais, datas e prazos estão certos? | parcela dos valores de referência presentes |
| Onde uma resposta errada deu errado? | primeira etapa que falhou: busca, geração ou citação |

<details>
<summary>Como as notas são calculadas</summary>

O corte em 5, 10 ou 20 conta leis distintas nas notas de lei e trechos recuperados nas notas de artigo, então as duas não se comparam no mesmo k. Uma lista curta de resultados pode baixar as notas de lei, e o relatório mostra quantas leis distintas voltaram. No nDCG, um trecho ocupa uma posição para cada lei ou artigo do gabarito que traz pela primeira vez, e 1,0 significa que todos vieram primeiro. O relatório também mostra a média de artigos por trecho: confira antes de comparar sistemas que cortam as leis de formas diferentes.

</details>

### Vazamento

As perguntas vêm do manual de perguntas e respostas da Receita. O manual não é indexado, mas alguns pareceres o transcrevem, e o próprio manual copia leis. Então a resposta pode estar dentro da base. Cada resposta de referência é marcada pelo quanto dela foi copiado:

1. **Detectar.** Sequências de 13 palavras iguais às da base, o corte da [análise de contaminação do GPT-3](https://arxiv.org/abs/2005.14165). A resposta conta como copiada quando pelo menos metade dela está coberta.
2. **Classificar.** Copiar uma lei ou um ato normativo é o que a busca deve achar. Copiar o manual por meio de um parecer é vazamento.
3. **Ler o que as regras não decidem.** Os vereditos estão em [configs/leak_review_v2.json](configs/leak_review_v2.json). Um modelo (Claude) os leu a partir de trechos, não uma pessoa. Foram lidos na base v2.0 e conferidos nesta.
4. **Mostrar os dois.** A nota principal tira as cópias vazadas e as não lidas. A nota completa fica ao lado.

| Divisão | Limpa | Copia uma lei | Copia o ato de origem | Vazada |
|---|---|---|---|---|
| Desenvolvimento, 501 | 435 | 39 | 25 | 2 |
| Teste, 214 | 189 | 15 | 10 | 0 |
| Versão 2, desenvolvimento, 501 | 397 | 41 | 45 | 18 |
| Versão 2, teste, 214 | 174 | 16 | 16 | 8 |

Na versão 1 nenhuma resposta do teste vazou, e as notas de artigo no teste são as mesmas com o corte em um quarto. A base mais completa da versão 2 tem mais pareceres que transcrevem o manual, e lá 8 respostas do teste vazaram. Uma resposta reescrita com outras palavras não é pega. Cada relatório grava o hash das respostas avaliadas, a versão da regra de marcação e o hash dos vereditos.

Referências: [Lewis et al.](https://arxiv.org/abs/2008.02637), sobre a sobreposição entre perguntas e dados de treino, e [Kapoor e Narayanan](https://arxiv.org/abs/2207.07048), sobre vazamento em pesquisa com aprendizado de máquina.

## Resultados

### Versão 2: base mais completa e trechos cortados por artigo

A versão 2 roda sobre uma [base reconstruída](https://github.com/eduseiti/br-taxqa-r_v2.0) com referências corrigidas, então **os números dela não se comparam com os da versão 1**. Uma pergunta foi testada: trechos cortados em cada artigo, com a lei e o artigo escritos neles, dão respostas melhores que janelas de tamanho fixo? Os dois sistemas usam busca híbrida com reranking e leem a mesma quantidade de texto (2.478 tokens). O de um artigo por trecho reordena 30 candidatos e o de janelas fixas, 20, porque trechos menores precisam de mais para preencher esse espaço. Uma rodada de teste, com a regra [escrita antes](experiments/07-test-v2.md), sem as respostas vazadas.

| Teste | Janelas fixas | Um artigo por trecho | Mudança, intervalo de 95% |
|---|---|---|---|
| **F1 de citação de artigo** | 0,38 | 0,42 | -0,004 a +0,081 |
| F1 de citação de lei | 0,53 | 0,55 | -0,020 a +0,067 |
| Recall@5 de artigo | 0,37 | 0,38 | -0,033 a +0,053 |
| Valores de referência na resposta | 0,31 | 0,33 | -0,045 a +0,078 |

**O teste não mostra que cortar por artigo responde melhor.** O número subiu, mas o intervalo inclui zero. No desenvolvimento a busca tinha melhorado com clareza (parcela dos artigos citados que chega ao modelo: 0,31 para 0,36 com reranking), e as respostas não (F1 de 0,376 para 0,394).

### Versão 1

| Versão | O que mudou | Recall@5 de artigo, dev | F1 de artigo, dev | F1 de artigo, teste | No sistema |
|---|---|---|---|---|---|
| Sem busca | o modelo responde de memória | | 0,255 | 0,25 | não |
| Linha de base | busca por embeddings em trechos de tamanho fixo | 0,373 | 0,343 | 0,34 | `--search dense --no-rerank` |
| + corte por artigo | trechos cortados nos limites dos artigos | 0,370 | não medido | não medido | **não**, rejeitado |
| + BM25 | busca por palavras-chave | 0,380 | não medido | não medido | **não**, rejeitado sozinho |
| **Atual** | BM25 + reranking de 20 candidatos | **0,410** | **0,371** | **0,40** | sim, é o padrão |

Recall@5 é a parcela dos artigos citados que aparece nos 5 trechos que o modelo lê. Todos os números aqui tiram as [respostas vazadas](#vazamento): 2 no desenvolvimento, nenhuma no teste.

No teste, o atual contra a linha de base, com intervalos de 95% (bootstrap pareado): F1 de artigo +0,067 (+0,021 a +0,117), F1 de lei +0,083 (+0,041 a +0,125) e recall@5 de artigo +0,077 (+0,032 a +0,124).

![Resultados no teste por versão](assets/results.svg)

**O que não melhorou.** O modelo informa 28% dos valores, alíquotas e datas da resposta de referência, contra 29% na linha de base e 38% sem busca.

## Da linha de base até hoje

Cada passo teve a hipótese e a regra de decisão registradas no git antes do código.

| Passo | Veredito | O que ensinou | Por que levou ao próximo |
|---|---|---|---|
| [01 · Corte por artigo](experiments/01-article-chunking.md) | rejeitado | cortar no artigo, sozinho, não ajudou | as palavras da pergunta podem importar: testar busca por palavras-chave |
| [02 · Busca híbrida](experiments/02-hybrid-search.md) | rejeitada pela regra | o recall@20 subiu de 0,544 para 0,590, o recall@5 quase não mudou | o texto certo estava entre os candidatos, mal ordenado |
| [03 · Reranking](experiments/03-reranking.md) | mantido, por pouco | a ordenação valeu 0,03 no recall@5 de artigo | ainda vale a pena trabalhar na busca? |
| [04 · Controle](experiments/04-oracle-control.md) | a busca ainda importa | com os artigos citados em mãos, o F1 de artigo vai de 0,37 para 0,58 | vale. E o modelo e o gabarito limitam o resto |

Os arquivos dos experimentos mostram todas as perguntas do desenvolvimento. Tirar as 2 vazadas não muda nenhum veredito.

![Ciclo de melhoria: linha de base, classificar erros, ler uma amostra, escrever a hipótese, mudar uma coisa, manter ou desfazer, repetir](assets/improvement-loop.svg)

## Análise exploratória do corpus

Antes de escolher como indexar, eu leio e meço os documentos. Cada medida precisa mudar uma decisão. Foi daqui que a versão 2 partiu.

### O que aprendi

| Pergunta | O que encontrei | O que mudou |
|---|---|---|
| A base está inteira? | Na base da versão 1, o Código Civil era só o cabeçalho e a Constituição parava no artigo 24. Alguns pareceres eram outro ato com o mesmo número | Passei para a base reconstruída e medi tudo de novo |
| O problema continua o mesmo? | As notas caíram. Nos documentos com quase o mesmo texto, a busca dá o mesmo resultado, então o que mudou foi a base, e não a leitura ([relatório](experiments/05-corpus-gap.json)) | A base nova é uma nova linha de base |
| Que estrutura ela tem? | 208 dos 453 documentos têm artigos, 15.813 no total | Cortar nos artigos e manter janelas fixas no resto |
| Qual o tamanho de um artigo? | Mediana de 429 caracteres, 95% abaixo de 2.543, o maior com 32.566 | A maioria cabe num trecho. Os longos são divididos |
| Até que nível as referências apontam? | 36% apontam para dentro do artigo, um parágrafo ou inciso | Testar trechos menores |
| Há texto que compete sem ajudar? | O regulamento revogado de 1999, quase igual ao atual, nunca é citado e ocupa lugar no ranking | Um filtro a testar |
| A resposta já está na base? | Sim. Alguns pareceres transcrevem o próprio manual de perguntas e respostas | As respostas copiadas são marcadas e [ficam fora da nota principal](#vazamento) |

### Hipóteses e vereditos

Perguntas de desenvolvimento sem respostas copiadas, com a regra escrita antes de medir. Nota: fração dos artigos citados que chega a um contexto de 2.478 tokens, antes do reranking.

| Hipótese | Nota | Veredito |
|---|---|---|
| Controle: janelas fixas | 0,263 | |
| Escrever o nome da lei em cada trecho ajuda | 0,248 | Rejeitada |
| Um artigo por trecho ajuda | 0,314 | Aceita |
| Acrescentar parágrafos e incisos como trechos ajuda mais | 0,314 | Rejeitada: mesma nota, quase três vezes mais trechos |

No teste, o corte aceito não deu respostas claramente melhores. Em aberto: buscar um trecho pequeno e entregar o artigo inteiro ao modelo, filtrar regulamentos revogados e medir quantas palavras a pergunta e o texto legal têm em comum.

## Decisões

**Na versão 2, eu rodaria um artigo por trecho.** Ele achou mais artigos citados no desenvolvimento, e nada no teste diz que responde pior. Não afirmo que responde melhor.

**Na versão 1 eu usaria o sistema atual, e não o deixaria responder sozinho a um contribuinte.** Ela cita melhor que a linha de base em perguntas nas quais não foi ajustada. Com F1 de artigo de 0,40, uma pessoa ainda precisa conferir a fonte.

### O que cada versão entrega e o que custa

| | Sem busca | Linha de base | Atual |
|---|---|---|---|
| F1 de artigo, teste | 0,25 | 0,34 | **0,40** |
| Tempo de busca por pergunta | nenhum | 0,7 s | 2,3 s |
| Modelos locais | nenhum | embeddings | embeddings e um reranker de 2,3 GB |
| O que manter | um prompt | um índice | um índice, a busca por palavras-chave e o reranker |

Estas são escolhas da versão 1. Os tempos de busca são medianas de 20 perguntas do desenvolvimento, sem cache, num notebook Apple Silicon. A resposta em si custa cerca de US$ 0,0004 por pergunta.

| Cenário | Escolha | Motivo |
|---|---|---|
| Uma pessoa lê a resposta e confere a fonte | **Atual** | cita melhor, e 2 s são aceitáveis |
| Uma busca que precisa responder em menos de um segundo | **Linha de base** | só o reranker já passa disso |

Reordenar 20 candidatos em vez de 50 foi uma escolha feita depois de olhar o desenvolvimento. Nos 5 e 10 primeiros trechos não há diferença clara. Nos 20 primeiros, 50 candidatos se saem melhor.

### O que cada escolha custa

| Decisão | Por quê | Do que abro mão |
|---|---|---|
| As notas oficiais vêm só de regras | O mesmo arquivo sempre gera o mesmo relatório, sem custo | Regras não sabem se uma resposta em texto livre está completa |
| Separar por pergunta, não por grupo ligado | As perguntas ligadas formam um grupo de 226, maior que o teste inteiro | Algumas perguntas do teste têm uma ligada no desenvolvimento, então o relatório dá a nota dos dois grupos separadamente |
| Notas de lei contam leis distintas | Numa simulação, cortar as leis em mais trechos mudava o recall do mesmo ranking | Notas de lei e de artigo não se comparam no mesmo k |
| Data de norma não conta como valor da resposta | "Lei 9.250, de 1995" era lido como algo que a resposta precisava conter | É um padrão de texto, e uma forma nunca vista pode escapar |
| Teste usado poucas vezes | Na versão 1, uma para a linha de base e outra para o sistema final. Na versão 2, uma rodada com os dois | Demoro mais a saber o número que importa |

### Metas

Escritas para o desenvolvimento (501 perguntas) antes da linha de base, para eu não poder mudar depois. Uma das quatro foi atingida: a posição da primeira lei certa (MRR).

| Métrica | Meta | Linha de base | Atual |
|---|---|---|---|
| Recall@5 por documento | 0,80 | 0,59 | 0,64 |
| Recall@20 por documento | 0,90 | 0,78 | 0,81 |
| Recall@5 por artigo | 0,70 | 0,37 | 0,41 |
| MRR por documento | 0,70 | 0,65 | **0,71** |

## Limites e próximos passos

**Limites do sistema e da avaliação**

- O teste tem 214 perguntas. Os intervalos têm cerca de 0,04 para cada lado, então um ganho real menor não aparece.
- Na versão 2 os dois sistemas reordenam 20 e 30 candidatos, porque trechos de um artigo precisam de mais para encher o contexto. No desenvolvimento, 30 candidatos não ajudaram as janelas fixas.

- Na versão 1, a cópia de algumas normas na base está incompleta. O Código Civil é só o cabeçalho, a Constituição para no art. 24, e algumas entradas são o menu de um site ou um índice no lugar da norma. No desenvolvimento, 79 dos 90 pares de lei e artigo citados que nenhum trecho carrega vêm disso, então nenhuma busca os alcança. A versão 1 mantém o corpus como foi publicado, e a versão 2 usa o reconstruído.
- Regras não dizem se uma resposta em texto livre está completa ou correta. Uma exceção omitida, sem número, passa despercebida.
- Algumas perguntas citam mais de 5 leis, então um sistema perfeito chega a 0,964 de recall@5 por documento no desenvolvimento.
- Datas de norma são ignoradas por padrão de texto. Uma forma não vista nos dados pode ser lida como valor, e alguns documentos numerados podem perder uma data verdadeira.
- Achar os valores de referência não pune um número errado a mais. Leia essa nota junto com quantos dos números informados estão certos.
- Depois que a linha de base rodou no teste, corrigi o número de artigo anotado em um trecho.
- A busca cobre só os documentos que a base cita, o que é mais fácil que procurar em toda a legislação tributária.
- O modelo é chamado pelo nome, não por uma versão fixa.
- A precisão da busca conta só o que voltou, então devolver poucos resultados não é punido.
- Um sistema que não diz quais artigos os seus trechos contêm tira zero em artigo.
- Referências a leis sem o ano podem ser ambíguas e ficam sem resolver.

**Trabalhos futuros**

| Ideia | Por que aqui | Fonte |
|---|---|---|
| Achar o trecho pequeno e entregar o artigo inteiro ao modelo | Cortar por artigo melhorou a busca com mais clareza que as respostas | [Prior et al.](https://arxiv.org/abs/2605.19806) |
| Filtrar regulamentos revogados antes de ordenar | Um gêmeo revogado do regulamento principal ocupa lugar no ranking | Medido no desenvolvimento, ainda não testado |
| Buscar com uma resposta hipotética (HyDE) | As pessoas perguntam com palavras do dia a dia, a lei responde com as dela | [Gao et al.](https://arxiv.org/abs/2212.10496) |
| Descrever cada trecho com um modelo antes de indexar | Meu cabeçalho de uma linha não ajudou. Um contexto escrito talvez ajude | [Contextual Retrieval](https://www.anthropic.com/engineering/contextual-retrieval) |
| Um conjunto de teste maior | Hoje ganhos abaixo de 0,04 são invisíveis | |
| Colocar no ar: API, monitoramento e atualização da base | Nada aqui atende um usuário ainda | |
| Aplicar o mesmo método em jurisprudência e depois em perguntas de vários turnos | Para ver se ele se sustenta fora do imposto de renda | [JurisTCU](https://arxiv.org/abs/2503.08379), [MTRAG](https://github.com/IBM/mt-rag-benchmark) |
| Avaliar as respostas fato por fato | Regras não sabem se uma resposta está completa | |

Ficam de fora por enquanto: busca por agente ([muda a arquitetura](https://recsys.substack.com/p/information-retrieval-in-2026-the) e encarece cada pergunta), treinar encoders ([Erbacher et al.](https://arxiv.org/abs/2612.31336)) e modelos de decisão pagos para reranking ([Liu et al.](https://arxiv.org/abs/2612.33328)).

## Como rodar

De ponta a ponta com Docker, em dados inventados, sem rede e sem chave:

```bash
docker compose run --rm demo
docker compose run --rm test
```

O sistema real, também em Docker. O Docker no Mac não acessa o chip gráfico, então indexar lá dentro leva horas:

```bash
docker compose run --rm app download --dataset v2
docker compose run --rm app index --dataset v2 --chunking one-article --index data/index-v2-one-article
docker compose run --rm app retrieve --dataset v2 --index data/index-v2-one-article --candidates 30 --context-tokens 2478
docker compose run --rm app answer --dataset v2 --mode rag --index data/index-v2-one-article --candidates 30 --context-tokens 2478
```

Os mesmos comandos rodam com [uv](https://docs.astral.sh/uv/), e a indexação leva uns 20 minutos num notebook Apple Silicon:

```bash
uv sync --extra embed --extra api
uv run br-tax-rag download --dataset v2
uv run br-tax-rag index --dataset v2 --chunking one-article --index data/index-v2-one-article
uv run br-tax-rag estimate --dataset v2 --index data/index-v2-one-article   # custo antes de pagar
uv run br-tax-rag answer --dataset v2 --mode rag --index data/index-v2-one-article --candidates 30 --context-tokens 2478
uv run br-tax-rag evaluate data/predictions-v2-rag-dev.jsonl --dataset v2
uv run br-tax-rag compare antes.json depois.json --without-leak
uv run pytest
```

Sem `--dataset v2`, os comandos rodam a versão 1. O `answer` precisa de `OPENAI_API_KEY` no ambiente ou no `.env`, e para no teto de US$ 5. O teste exige `--split test --milestone final`.

<details>
<summary>Arquivo de respostas</summary>

Um objeto JSON por linha, mostrado aqui em várias linhas:

```json
{"question_id": "001",
 "retrieved": [{"doc_id": "Lei nº 9.250", "articles": ["8", "9"], "score": 0.9, "in_context": true}],
 "answer": "...",
 "citations": [{"doc_id": "Lei nº 9.250", "article": "8"}], "insufficient": false,
 "input_tokens": 0, "output_tokens": 0, "cost_usd": 0, "latency_ms": 0}
```

A lista `retrieved` está na ordem do ranking.

</details>

## Dados e licença

A versão 2 usa a [reconstrução v2.0](https://github.com/eduseiti/br-taxqa-r_v2.0) de eduseiti (CC BY 4.0 como declarado na base, commit 9087e298). Só os dados são usados, não o código. A BR-TaxQA-R é do grupo de deep learning da Unicamp, sob licença [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Ela é baixada, não fica guardada aqui. O código é [Apache 2.0](LICENSE).
