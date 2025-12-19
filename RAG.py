import numpy as np
import pandas as pd
import networkx as nx
from google import genai
from google.genai import types
from sklearn.metrics.pairwise import cosine_similarity
import spacy
from spacy.pipeline import EntityRuler

CLIENT = genai.Client(api_key='AIzaSyAWH7o9D1n0qVTR1cqGlg7Vz7usk8BXmtA')
EMBEDDING_MODEL_ID = MODEL_ID = "gemini-embedding-001"
MODEL_ID = "gemini-2.5-flash"

def embed_prompt(text, client):
    response = client.models.embed_content(
        model=EMBEDDING_MODEL_ID,
        contents=text,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY")
    )
    return response.embeddings[0].values

def pesquisador_existe(nome, df_pesquisadores):
    '''
    Verifica se um pesquisador existe no DataFrame.
    Args:
        nome (str): Nome completo do pesquisador.
        df_pesquisadores (pd.DataFrame): DataFrame contendo os pesquisadores.
    Returns:
        bool: True se o pesquisador existir, False caso contrário.
    '''
    return not df_pesquisadores[df_pesquisadores['nome_completo'] == nome].empty

def grafo_projetos(df_projetos_unicos, df_pesquisadores):
    '''
    Cria um grafo de colaborações entre pesquisadores com base nos projetos.
    Args:
        df_projetos (pd.DataFrame): DataFrame contendo os projetos.
        df_pesquisadores (pd.DataFrame): DataFrame contendo os pesquisadores.
    Returns:
        nx.Graph: Grafo de colaborações.
    '''
    G = nx.Graph()
    df_projetos_unicos_subset = df_projetos_unicos

    for _, row in df_projetos_unicos_subset.iterrows():
        pesquisadores = row['membros']
        #converte string para lista
        pesquisadores = pesquisadores.split('; ')
        for i in range(len(pesquisadores)):
            if pesquisador_existe(pesquisadores[i], df_pesquisadores):
                # adiciona o nó do pesquisador se não existir
                if not G.has_node(pesquisadores[i]):
                    G.add_node(pesquisadores[i])
                for j in range(i + 1, len(pesquisadores)):
                    if pesquisador_existe(pesquisadores[j], df_pesquisadores):
                        if not G.has_node(pesquisadores[j]):
                            G.add_node(pesquisadores[j])
                        # adiciona a aresta entre os pesquisadores
                        if G.has_edge(pesquisadores[i], pesquisadores[j]):
                            G[pesquisadores[i]][pesquisadores[j]]['weight'] += 1
                        else:
                            G.add_edge(pesquisadores[i], pesquisadores[j], weight=1)
    return G

def grafo_artigos(df_artigos_unicos, df_pesquisadores):
    '''
    Cria um grafo de colaborações entre pesquisadores com base nos artigos.
    Args:
        df_artigos (pd.DataFrame): DataFrame contendo os artigos.
        df_pesquisadores (pd.DataFrame): DataFrame contendo os pesquisadores.
    Returns:
        nx.Graph: Grafo de colaborações.
    '''
    G = nx.Graph()
    df_artigos_unicos_subset = df_artigos_unicos

    for _, row in df_artigos_unicos_subset.iterrows():
        autores = row['autores']
        #converte string para lista
        autores = autores.split('; ')
        for i in range(len(autores)):
            if pesquisador_existe(autores[i], df_pesquisadores):
                # adiciona o nó do pesquisador se não existir
                if not G.has_node(autores[i]):
                    G.add_node(autores[i])
                for j in range(i + 1, len(autores)):
                    if pesquisador_existe(autores[j], df_pesquisadores):
                        if not G.has_node(autores[j]):
                            G.add_node(autores[j])
                        # adiciona a aresta entre os pesquisadores
                        if G.has_edge(autores[i], autores[j]):
                            G[autores[i]][autores[j]]['weight'] += 1
                        else:
                            G.add_edge(autores[i], autores[j], weight=1)
    return G

def colaboradores_pesquisador(nome, G):
    '''
    Retorna os colaboradores de um pesquisador no grafo.
    Args:
        nome (str): Nome completo do pesquisador.
        G (nx.Graph): Grafo de colaborações.
    Returns:
        dict: Dicionário com os colaboradores e o número de colaborações.
    '''
    if not G.has_node(nome):
        return None
    colaboradores = {}
    for neighbor in G.neighbors(nome):
        colaboradores[neighbor] = G[nome][neighbor]['weight']
    return colaboradores

# dado um nome de pesquisador, retorna uma lista de hash dos projetos em que ele participou
def projetos_do_pesquisador(nome, df_projetos, df_pesquisadores):
    '''
    Retorna a lista de hashes de projetos de um pesquisador.
    Args:
        nome (str): Nome completo do pesquisador.
        df_projetos (pd.DataFrame): DataFrame contendo os projetos.
    Returns:
        list: Lista de hashes de projetos do pesquisador.
    '''
    if not pesquisador_existe(nome, df_pesquisadores):
        return None
    projetos = df_projetos[df_projetos['nome_integrante'] == nome]['hash_projeto'].unique().tolist()
    return projetos

# dado um nome de pesquisador, retorna uma lista de hash dos artigos em que ele participou
def artigos_do_pesquisador(nome, df_artigos, df_pesquisadores):
    '''
    Retorna a lista de hashes de artigos de um pesquisador.
    Args:
        nome (str): Nome completo do pesquisador.
        df_artigos (pd.DataFrame): DataFrame contendo os artigos.
    Returns:
        list: Lista de hashes de artigos do pesquisador.
    '''
    if not pesquisador_existe(nome, df_pesquisadores):
        return None
    artigos = df_artigos[df_artigos['autor_nome'] == nome]['hash_artigo'].unique().tolist()
    return artigos

# dado duas listas de hashes de projetos, retorna a lista de hashes em comum
def projetos_em_comum(projetos1, projetos2):
    '''
    Retorna a lista de hashes de projetos em comum entre duas listas.
    Args:
        projetos1 (list): Lista de hashes de projetos do primeiro pesquisador.
        projetos2 (list): Lista de hashes de projetos do segundo pesquisador.
    Returns:
        list: Lista de hashes de projetos em comum.
    '''
    return list(set(projetos1) & set(projetos2))

# dado duas listas de hashes de artigos, retorna a lista de hashes em comum
def artigos_em_comum(artigos1, artigos2):
    '''
    Retorna a lista de hashes de artigos em comum entre duas listas.
    Args:
        artigos1 (list): Lista de hashes de artigos do primeiro pesquisador.
        artigos2 (list): Lista de hashes de artigos do segundo pesquisador.
    Returns:
        list: Lista de hashes de artigos em comum.
    '''
    return list(set(artigos1) & set(artigos2))


# dado o nome de dois pesquisadores, retorna as colaborações entre eles
def colaboracoes_entre_pesquisadores(nome1, nome2, grafo_projetos, grafo_artigos, df_projetos, df_artigos, df_pesquisadores):
    '''
    Retorna as colaborações entre dois pesquisadores.
    Args:
        nome1 (str): Nome completo do primeiro pesquisador.
        nome2 (str): Nome completo do segundo pesquisador.
        grafo_projetos (nx.Graph): Grafo de colaborações baseado em projetos.
        grafo_artigos (nx.Graph): Grafo de colaborações baseado em artigos.
        df_projetos (pd.DataFrame): DataFrame contendo os projetos.
        df_artigos (pd.DataFrame): DataFrame contendo os artigos.
    Returns:
        dict: Dicionário com as colaborações em projetos e artigos.
    '''
    if grafo_projetos.has_edge(nome1, nome2):
        peso_projetos = grafo_projetos[nome1][nome2]['weight']
        projetos1 = projetos_do_pesquisador(nome1, df_projetos, df_pesquisadores)
        projetos2 = projetos_do_pesquisador(nome2, df_projetos, df_pesquisadores)
        projetos_comuns = projetos_em_comum(projetos1, projetos2)
    else:
        peso_projetos = 0
    if grafo_artigos.has_edge(nome1, nome2):
        peso_artigos = grafo_artigos[nome1][nome2]['weight']
        artigos1 = artigos_do_pesquisador(nome1, df_artigos, df_pesquisadores)
        artigos2 = artigos_do_pesquisador(nome2, df_artigos, df_pesquisadores)
        artigos_comuns = artigos_em_comum(artigos1, artigos2)
    else:
        peso_artigos = 0
    
    colaboracoes = {
        'projetos': {
            'peso': peso_projetos,
            'hash_projetos_comuns': projetos_comuns if peso_projetos > 0 else []
        },
        'artigos': {
            'peso': peso_artigos,
            'hash_artigos_comuns': artigos_comuns if peso_artigos > 0 else []
        }
    }
    return colaboracoes

def sub_grafo_colaboradores(nome, g, d, max_d=2):
    '''
    Dado o nome de um pesquisador, retorna o sub-grafo da rede social de colaboração até 2 níveis de distância.
    Args:
        nome (str): Nome completo do pesquisador.
        g (nx.Graph): Grafo de colaborações.
        d (int): Distância (nível) atual.
        max_d (int): Distância (nível) máxima.
    Returns:
        nx.Graph: Sub-grafo da rede social de colaboração.
    '''
    if not g.has_node(nome):
        return None
    if d > max_d:
        return nx.Graph()
    sub_g = nx.Graph()
    for neighbor in g.neighbors(nome):
        sub_g.add_node(neighbor)
        sub_g.add_edge(nome, neighbor, weight=g[nome][neighbor]['weight'])
        sub_sub_g = sub_grafo_colaboradores(neighbor, g, d + 1, max_d)
        sub_g = nx.compose(sub_g, sub_sub_g)
    return sub_g

def resposta_final(query, contexto, client=CLIENT, teste_boolean=False):
    '''
    Gera uma resposta final para a query dada um contexto usando o modelo de linguagem.
    Args:
        query (str): Pergunta do usuário.
        contexto (str): Contexto relevante para a pergunta.
        client (genai.Client): Cliente da API GenAI.
    Returns:
        str: Resposta gerada pelo modelo.
    '''
    if teste_boolean:
        prompt = f'''Você é um assistente especializado em responder perguntas sobre pesquisadores acadêmicos com base em dados de projetos e artigos científicos.
Responda a seguinte pergunta de forma clara e objetiva.
Pergunta: {query}
Resposta:'''
    else:
        prompt = f'''Você é um assistente especializado em responder perguntas sobre pesquisadores acadêmicos com base em dados de projetos e artigos científicos.
Responda a seguinte pergunta com base no contexto fornecido de forma clara e objetiva.
Pergunta: {query}
Contexto: {contexto}
Resposta:'''
    
    response = client.models.generate_content(
        model=MODEL_ID,
        contents=prompt,)
    return response.text


def NER_system(prompt):
    nlp = spacy.load("pt_core_news_lg")
    ruler = nlp.add_pipe("entity_ruler", before="ner")
    patterns = [
        {"label": "ARTIGO", "pattern": [{"LOWER": "artigo"}]},
        {"label": "ARTIGO", "pattern": [{"LOWER": "artigos"}]},
        {"label": "PROJETO", "pattern": [{"LOWER": "projeto"}]},
        {"label": "PROJETO", "pattern": [{"LOWER": "projetos"}]}
    ]

    ruler.add_patterns(patterns)
    doc = nlp(prompt)
    artigo = False
    projeto = False
    tema = []
    pesquisadores = []
    
    for ent in doc.ents:
        if ent.label_ == 'ARTIGO':
            artigo = True
        elif ent.label_ == 'PROJETO':
            projeto = True
        elif ent.label_ == 'MISC':
            tema.append(ent.text)
        elif ent.label_ == 'PER':
            pesquisadores.append(ent.text)

    entidades = {
        'artigo': artigo,
        'projeto': projeto,
        'tema': tema,
        'pesquisadores': pesquisadores
    }

    return entidades
    
def busca_vetorial(embedding_query, df, coluna_texto, coluna_embedding, top_k=10):
    '''
    Realiza a busca vetorial por similaridade de cosseno.
    Args:
        embedding_query (list): Embedding da query.
        df (pd.DataFrame): DataFrame contendo os dados a serem buscados.
        coluna_texto (str): Nome da coluna que contém o texto.
        coluna_embedding (str): Nome da coluna que contém os embeddings.
        top_k (int): Número de resultados mais similares a retornar.
    Returns:
        list: Lista de strings formatadas com similaridade e texto.
    '''
    # Garante que os embeddings estão no formato correto para o scikit-learn ou numpy
    if df.empty:
        return []
    
    # Converte a coluna de embeddings (que são listas) para uma matriz numpy
    matrix_embeddings = np.array(df[coluna_embedding].tolist())
    query_vector = np.array(embedding_query).reshape(1, -1)
    
    # Calcula similaridade
    similarities = cosine_similarity(query_vector, matrix_embeddings).flatten()
    top_indices = similarities.argsort()[-top_k:][::-1]
    
    print(f"Top indices selecionados: {top_indices}")

    resultados = []
    for idx in top_indices:
        texto = df.iloc[idx][coluna_texto]
        score = similarities[idx]
        resultados.append(f"[Similaridade: {score:.2f}] {texto}")
    
    print(f"--- Resultados da Busca Vetorial ---\n")
    for res in resultados:
        print(res)
    print(f"\n-----------------------------\n")
          
    return resultados

def recuperar_dados_estruturais(entidades, dict_dados):
    '''
    Realiza a navegação no grafo baseada nas entidades encontradas (Graph Traversal).
    Args:
        entidades (dict): Dicionário com as entidades extraídas da query.
        dict_dados (dict): Dicionário contendo os DataFrames e grafos necessários.

    Returns:
        str: Texto com informações estruturais baseadas nas entidades encontradas.
    '''
    pesquisadores = entidades['pesquisadores']
    texto_estrutural = []
    # Caso 1: Relação entre dois ou mais pesquisadores citados
    if len(pesquisadores) >= 2:
        # Itera sobre todos os pares de pesquisadores citados
        for i in range(len(pesquisadores)):
            for j in range(i+1, len(pesquisadores)):
                colabs = colaboracoes_entre_pesquisadores(
                    pesquisadores[i], pesquisadores[j], 
                    dict_dados['G_projetos'], dict_dados['G_artigos'], 
                    dict_dados['df_projetos'], dict_dados['df_artigos'],
                    dict_dados['df_pesquisadores']
                )
                
                if colabs['projetos']['peso'] > 0:
                    texto_estrutural.append(f"O pesquisador {pesquisadores[i]} e {pesquisadores[j]} possuem {colabs['projetos']['peso']} projetos em comum.")
                
                if colabs['artigos']['peso'] > 0:
                    texto_estrutural.append(f"O pesquisador {pesquisadores[i]} e {pesquisadores[j]} publicaram {colabs['artigos']['peso']} artigos juntos.")

    # Caso 2: Apenas um pesquisador citado (Exploração de Vizinhança)
    elif len(pesquisadores) == 1:
        p = pesquisadores[0]
        # Pega colaboradores diretos (Projetos)
        colabs_proj = colaboradores_pesquisador(p, dict_dados['G_projetos'])
        if colabs_proj:
            top_colabs = sorted(colabs_proj.items(), key=lambda x: x[1], reverse=True)[:5]
            nomes_colabs = ", ".join([f"{nome} ({peso}x)" for nome, peso in top_colabs])
            texto_estrutural.append(f"Principais colaboradores de {p} em projetos: {nomes_colabs}.")
            
        # Pega colaboradores diretos (Artigos)
        colabs_art = colaboradores_pesquisador(p, dict_dados['G_artigos'])
        if colabs_art:
            top_colabs = sorted(colabs_art.items(), key=lambda x: x[1], reverse=True)[:5]
            nomes_colabs = ", ".join([f"{nome} ({peso}x)" for nome, peso in top_colabs])
            texto_estrutural.append(f"Principais coautores de {p} em artigos: {nomes_colabs}.")

    print(f"--- Dados Estruturais Recuperados ---\n{texto_estrutural}\n-----------------------------\n")
    return "\n".join(texto_estrutural)

def RAG_system(prompt, dict_dados):
    '''
    Função principal que orquestra a recuperação Híbrida e gera a resposta.
    Args:
        prompt (str): Pergunta do usuário.
        dict_dados (dict): Dicionário contendo os DataFrames e grafos necessários.
    Returns:
        str: Resposta gerada pelo sistema RAG.
    '''
    print(f"--- Processando Query: {prompt} ---")
    
    # 1. Extração de Entidades (NER)
    entidades = NER_system(prompt)
    print(f"\nEntidades detectadas: {entidades}\n\n")
    
    contexto_acumulado = []
    
    # 2. Recuperação Estrutural (GraphRAG) - Focado no "Quem" e "Com quem"
    # Se houver pesquisadores citados, buscamos no grafo.
    if entidades['pesquisadores']:
        dados_grafo = recuperar_dados_estruturais(entidades, dict_dados)
        if dados_grafo:
            contexto_acumulado.append(f"INFO ESTRUTURAL (REDE DE COLABORAÇÃO):\n{dados_grafo}")
    
    # 3. Recuperação Vetorial (Semantic RAG) - Focado no "O quê" (Temas)
    # Gera o embedding da pergunta
    query_embedding = embed_prompt(prompt, CLIENT)
    
    # Se o usuário não especificou, busca em ambos. Se especificou, filtra.
    busca_todos = not (entidades['artigo'] or entidades['projeto'])
    
    if entidades['projeto'] or busca_todos:
        resultados_proj = busca_vetorial(
            query_embedding, 
            dict_dados['df_projetos_unicos'], 
            'frase_projeto', 
            'embedding'
        )
        if resultados_proj:
            contexto_acumulado.append("INFO SEMÂNTICA (PROJETOS RELEVANTES):\n" + "\n".join(resultados_proj))

    if entidades['artigo'] or busca_todos:
        resultados_art = busca_vetorial(
            query_embedding, 
            dict_dados['df_artigos_unicos'], 
            'frase_artigo', 
            'embedding'
        )
        if resultados_art:
            contexto_acumulado.append("INFO SEMÂNTICA (ARTIGOS RELEVANTES):\n" + "\n".join(resultados_art))
            
    # 4. Montagem do Contexto Final
    contexto_final = "\n\n".join(contexto_acumulado)
    
    if not contexto_final:
        contexto_final = "Não foram encontradas informações relevantes na base de dados (grafos ou vetores)."

    # 5. Geração da Resposta (LLM)
    resposta = resposta_final(prompt, contexto_final, CLIENT)
    
    return resposta

def main():
    print('Carregando bases de dados...')
    df_pesquisadores = pd.read_parquet('db_02\\pesquisadores.parquet')
    df_universidades = pd.read_parquet('db_02\\universidades.parquet')
    df_projetos = pd.read_parquet('db_02\\projetos.parquet')
    df_projetos_unicos = pd.read_parquet('db_02\\projetos_unicos.parquet')
    df_artigos = pd.read_parquet('db_02\\artigos.parquet')
    df_artigos_unicos = pd.read_parquet('db_02\\artigos_unicos.parquet')

    df_universidades = df_universidades[['codigo_universidade', 'nome_universidade']]
    df_universidades = df_universidades[df_universidades['nome_universidade']!= ""].reset_index(drop=True)
    df_universidades = df_universidades.drop_duplicates(subset=['codigo_universidade', 'nome_universidade']).reset_index(drop=True)

    df_projetos = df_projetos.drop_duplicates(subset=['hash_projeto', 'cnpq_id', 'nome_integrante']).reset_index(drop=True)
    df_projetos_unicos = df_projetos_unicos.drop_duplicates(subset=['hash_projeto', 'membros']).reset_index(drop=True)
    df_artigos = df_artigos.drop_duplicates(subset=['hash_artigo', 'cnpq_id', 'autor_nome']).reset_index(drop=True)
    df_artigos_unicos = df_artigos_unicos.drop_duplicates(subset=['hash_artigo', 'autores']).reset_index(drop=True)
    
    print('Carregando grafo de redes de colaboração...')
    G_projetos = grafo_projetos(df_projetos_unicos, df_pesquisadores)
    G_artigos = grafo_artigos(df_artigos_unicos, df_pesquisadores)

    dict_dados = {
        'df_pesquisadores': df_pesquisadores,
        'df_universidades': df_universidades,
        'df_projetos': df_projetos,
        'df_projetos_unicos': df_projetos_unicos,
        'df_artigos': df_artigos,
        'df_artigos_unicos': df_artigos_unicos,
        'G_projetos': G_projetos,
        'G_artigos': G_artigos
    }
    print('Dados carregados...')
    while True:
        user_query = input("Digite sua pergunta sobre pesquisadores (ou 'sair' para encerrar): ")
        if user_query.lower() == 'sair':
            break
        resposta = RAG_system(user_query, dict_dados)
        print(f"Resposta:\n{resposta}\n")

    print('Encerrando o sistema RAG.')
    return

if __name__ == "__main__":
    main()