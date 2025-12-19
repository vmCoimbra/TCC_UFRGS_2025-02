import pandas as pd
import numpy as np
import os
import xml.etree.ElementTree as ET
import unicodedata
import hashlib
import re
from google import genai
from google.genai import types

FOLDER_PATH = r'curriculos_xmls.tar\teste_02'
CLIENT = genai.Client(api_key='AIzaSyA-iK35Szz2PjbD2OrM6zqaFpE4EosEX8w')
EMBEDDING_MODEL_ID = MODEL_ID = "gemini-embedding-001"  # @param ["gemini-embedding-001", "text-embedding-004"] {"allow-input": true, "isTemplate": true}

# criar colunas de embeddings nos dataframes de pesquisadores, universidades, projetos e artigos
# Utilizando função embed_fn criada nos manuais do Gemini 
# Link: https://github.com/google-gemini/cookbook/blob/main/examples/Talk_to_documents_with_embeddings.ipynb
def embed_fn(title, text, client):
    response = client.models.embed_content(
        model=EMBEDDING_MODEL_ID,
        contents=text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT",
            title=title
        )
    )
    return response.embeddings[0].values

def gerar_hash(titulo, ano):
    '''
    Gera um hash MD5 a partir de um texto.
    Args:
        text (str): Texto para gerar o hash.
    Returns:
        str: Hash MD5 do texto.
    '''
    texto_limpo = titulo.strip().lower()
    texto_limpo = unicodedata.normalize('NFKD', texto_limpo).encode('ASCII', 'ignore').decode('utf-8')
    texto_limpo = re.sub(r'[^a-z0-9]+', '', texto_limpo)
    texto_limpo = re.sub(' ', '', texto_limpo)

    text = f"{texto_limpo}_{ano}"
    hash_object = hashlib.md5(text.encode('utf-8'))
    return hash_object.hexdigest()

def extract_areas_from_artigo(artigo):
    '''
    Extrai as áreas do conhecimento de um artigo.
    Args:
        artigo (xml.etree.ElementTree.Element): Elemento XML do artigo.
    Returns:
        list: Lista de áreas do conhecimento.
    '''
    areas = []
    areas_node = artigo.find('AREAS-DO-CONHECIMENTO')
    if areas_node is None:
        return areas
    for area in areas_node:
        for key in (
            'NOME-DA-SUB-AREA-DO-CONHECIMENTO',
            'NOME-DA-AREA-DO-CONHECIMENTO',
            'NOME-GRANDE-AREA-DO-CONHECIMENTO',
            'NOME-DA-ESPECIALIDADE',
        ):
            val = area.attrib.get(key)
            if val:
                areas.append(val)
    seen = set()
    uniq = []
    for a in areas:
        if a not in seen:
            seen.add(a)
            uniq.append(a)
    return uniq

def extrair_dados_pesquisador(xml_file):
    '''
    Extrai os dados para a tabela pesquisador a partir do XML do Currículo Lattes.
    Args:
        xml_file (str): Caminho para o arquivo XML do Currículo Lattes.
    Returns:
        dict: Dicionário com os dados do pesquisador.
    ''' 
    tree = ET.parse(xml_file)
    root = tree.getroot()
    pesquisador_data = {}
    
    # Extração dos dados do pesquisador
    cnpq_id = root.attrib.get('NUMERO-IDENTIFICADOR')
    ultima_atualizacao = root.attrib.get('DATA-ATUALIZACAO')
    dados_gerais = root.find('DADOS-GERAIS')
    nome_completo = dados_gerais.attrib.get('NOME-COMPLETO')
    nome_em_citacoes = dados_gerais.attrib.get('NOME-EM-CITACOES-BIBLIOGRAFICAS')
    lista_nomes_em_citacoes = [nome.strip() for nome in nome_em_citacoes.split(';')] if nome_em_citacoes else []
    resumo_cv = dados_gerais.find('RESUMO-CV').attrib.get('TEXTO-RESUMO-CV-RH')
    endereco_prof = dados_gerais.find('ENDERECO').find('ENDERECO-PROFISSIONAL')
    codigo_universidade = endereco_prof.attrib.get('CODIGO-INSTITUICAO-EMPRESA')
    pesquisador_data = {
        'cnpq_id': cnpq_id,
        'nome_completo': nome_completo,
        'nomes_em_citacoes': lista_nomes_em_citacoes,
        'ultima_atualizacao': ultima_atualizacao,
        'resumo_cv': resumo_cv,
        'codigo_universidade': codigo_universidade
    }

    return pesquisador_data

def extrair_dados_universidade(xml_file):
    '''
    Extrai os dados para a tabela universidade a partir do XML do Currículo Lattes.
    Args:
        xml_file (str): Caminho para o arquivo XML do Currículo Lattes.
    Returns:
        dict: Dicionário com os dados da universidade.
    ''' 
    tree = ET.parse(xml_file)
    root = tree.getroot()
    universidade_data = {}
    
    dados_gerais = root.find('DADOS-GERAIS')
    endereco_prof = dados_gerais.find('ENDERECO').find('ENDERECO-PROFISSIONAL')
    codigo_universidade = endereco_prof.attrib.get('CODIGO-INSTITUICAO-EMPRESA')
    nome_universidade = endereco_prof.attrib.get('NOME-INSTITUICAO-EMPRESA')
    pais = endereco_prof.attrib.get('PAIS')
    estado = endereco_prof.attrib.get('UF')
    
    universidade_data = {
        'codigo_universidade': codigo_universidade,
        'nome_universidade': nome_universidade,
        'pais': pais,
        'estado': estado,
    }

    return universidade_data

def extrair_dados_projetos(xml_file):
    '''
    Extrai os dados para a tabela projetos a partir do XML do Currículo Lattes.
    Args:
        xml_file (str): Caminho para o arquivo XML do Currículo Lattes.
    Returns:
        list: Lista de dicionários com os dados dos projetos.
        list: Lista de dicionário com os dados dos projetos unicos.
    ''' 
    tree = ET.parse(xml_file)
    root = tree.getroot()
    projetos_data = []
    projetos_unicos_data = []

    dados_gerais = root.find('DADOS-GERAIS')
    atuacao_profissional = dados_gerais.find('ATUACOES-PROFISSIONAIS').findall('ATUACAO-PROFISSIONAL')
    for atuacao in atuacao_profissional:
        atividades_participacao = atuacao.findall('ATIVIDADES-DE-PARTICIPACAO-EM-PROJETO')
        for atividades in atividades_participacao:
            for participacao in atividades.findall('PARTICIPACAO-EM-PROJETO'):
                projeto = participacao.find('PROJETO-DE-PESQUISA')
                if projeto is not None:
                    titulo_projeto = projeto.attrib.get('NOME-DO-PROJETO')
                    descricao_projeto = projeto.attrib.get('DESCRICAO-DO-PROJETO')
                    ano_inicio = projeto.attrib.get('ANO-INICIO')
                    ano_fim = projeto.attrib.get('ANO-FIM')
                    natureza = projeto.attrib.get('NATUREZA')
                    situacao = projeto.attrib.get('SITUACAO')
                    # Gera o hash do projeto
                    hash_projeto = gerar_hash(titulo_projeto, ano_inicio)
                    
                    equipe_projeto = projeto.find('EQUIPE-DO-PROJETO')
                    lista_membros = []
                    if equipe_projeto is not None:
                        integrantes = equipe_projeto.findall('INTEGRANTES-DO-PROJETO')
                        for integrante in integrantes:
                            cnpq_id = integrante.attrib.get('NRO-ID-CNPQ')
                            nome_integrante = integrante.attrib.get('NOME-COMPLETO')
                            citacao_nome = integrante.attrib.get('NOME-COMPLETO')
                            
                            projeto_data = {
                                'hash_projeto': hash_projeto,
                                'titulo_projeto': titulo_projeto,
                                'descricao_projeto': descricao_projeto,
                                'ano_inicio': ano_inicio,
                                'ano_fim': ano_fim,
                                'natureza': natureza,
                                'situacao': situacao,
                                'cnpq_id': cnpq_id,
                                'nome_integrante': nome_integrante,
                                'citacao_nome': citacao_nome
                            }
                            projetos_data.append(projeto_data)
                            lista_membros.append(nome_integrante)
                    pesquisadores = "; ".join(lista_membros)
                    if situacao == 'CONCLUIDO':
                        frase_projeto = f"\
O projeto de pesquisa intitulado '{titulo_projeto}', iniciado em {ano_inicio} e concluído em {ano_fim}.\n \
O porjeto teve como obetivo {descricao_projeto}.\n \
O projeto contou com a participação dos pesquisadores: {pesquisadores}."
                    else:
                        frase_projeto = f"\
O projeto de pesquisa intitulado '{titulo_projeto}', iniciado em {ano_inicio}.\n \
O porjeto teve como obetivo {descricao_projeto}.\n \
O projeto contou com a participação dos pesquisadores: {pesquisadores}."
                    projeto_unico_data = {
                        'hash_projeto': hash_projeto,
                        'titulo_projeto': titulo_projeto,
                        'descricao_projeto': descricao_projeto,
                        'ano_inicio': ano_inicio,
                        'ano_fim': ano_fim,
                        'natureza': natureza,
                        'situacao': situacao,
                        'membros': pesquisadores,
                        'frase_projeto': frase_projeto
                    }
                    projetos_unicos_data.append(projeto_unico_data)
                    
    return projetos_data, projetos_unicos_data

def extrair_dados_artigos(xml_file):
    '''
    Extrai os dados para a tabela artigos a partir do XML do Currículo Lattes.
    Args:
        xml_file (str): Caminho para o arquivo XML do Currículo Lattes.
    Returns:
        list: Lista de dicionários com os dados dos artigos.
    ''' 
    tree = ET.parse(xml_file)
    root = tree.getroot()
    artigos_data = []
    artigos_unicos_data = []
    
    producoes_bibliograficas = root.find('PRODUCAO-BIBLIOGRAFICA')
    artigos_publicados = producoes_bibliograficas.find('ARTIGOS-PUBLICADOS')
    
    if artigos_publicados is not None:
        for artigo in artigos_publicados:
            titulo_artigo = artigo.find('DADOS-BASICOS-DO-ARTIGO').attrib.get('TITULO-DO-ARTIGO')
            ano_publicacao = artigo.find('DADOS-BASICOS-DO-ARTIGO').attrib.get('ANO-DO-ARTIGO')
            # Gera o hash do artigo
            hash_artigo = gerar_hash(titulo_artigo, ano_publicacao)
            doi = artigo.find('DADOS-BASICOS-DO-ARTIGO').attrib.get('DOI')
            areas_conhecimento = extract_areas_from_artigo(artigo)
            areas_conhecimento = ", ".join(areas_conhecimento)
            autores = artigo.findall('AUTORES')
            lista_membros = []
            if autores is not None:
                for autor in autores:
                    cnpq_id = autor.attrib.get('NRO-ID-CNPQ')
                    autor_nome = autor.attrib.get('NOME-COMPLETO-DO-AUTOR')
                    autor_citacao = autor.attrib.get('NOME-PARA-CITACAO')
                    artigo_data = {
                        'hash_artigo': hash_artigo,
                        'titulo_artigo': titulo_artigo,
                        'ano_publicacao': ano_publicacao,
                        'doi': doi,
                        'areas_conhecimento': areas_conhecimento,
                        'cnpq_id': cnpq_id,
                        'autor_nome': autor_nome,
                        'autor_citacao': autor_citacao
                    }
                    artigos_data.append(artigo_data)
                    lista_membros.append(autor_nome)
            pesquisadores = "; ".join(lista_membros)
            if doi != '' and doi is not None:
                frase_artigo = f"\
O artigo intitulado '{titulo_artigo}', publicado em {ano_publicacao}.\n \
O artigo está disponível no DOI: {doi}.\n \
As áreas do conhecimento relacionadas ao artigo são: {areas_conhecimento}.\n \
Os autores do artigo são: {pesquisadores}."
            else:
                frase_artigo = f"\
O artigo intitulado '{titulo_artigo}', publicado em {ano_publicacao}.\n \
As áreas do conhecimento relacionadas ao artigo são: {areas_conhecimento}.\n \
Os autores do artigo são: {pesquisadores}."
            artigo_unico_data = {
                'hash_artigo': hash_artigo,
                'titulo_artigo': titulo_artigo,
                'ano_publicacao': ano_publicacao,
                'doi': doi,
                'areas_conhecimento': areas_conhecimento,
                'autores': pesquisadores,
                'frase_artigo': frase_artigo
            }
            artigos_unicos_data.append(artigo_unico_data)

    return artigos_data, artigos_unicos_data

def busca_cnpq_id_nome(projetos, artigos, pesquisadores):
    '''
    Busca os CNPq IDs dos pesquisadores para preencher os dados faltantes nas bases de projetos e artigos.
    Args:
        projetos (pd.DataFrame): DataFrame com os dados dos projetos.
        artigos (pd.DataFrame): DataFrame com os dados dos artigos.
        pesquisadores (pd.DataFrame): DataFrame com os dados dos pesquisadores.
    Returns:
        pd.DataFrame, pd.DataFrame: DataFrames atualizados de projetos e artigos com os CNPq IDs preenchidos.
    '''
    cnpq_id_map = pesquisadores.set_index('nome_completo')['cnpq_id'].to_dict()
    
    projetos['cnpq_id'] = projetos.apply(
        lambda row: cnpq_id_map.get(row['nome_integrante'], row['cnpq_id']),
        axis=1
    )

    artigos['cnpq_id'] = artigos.apply(
        lambda row: cnpq_id_map.get(row['autor_nome'], row['cnpq_id']),
        axis=1
    )
    return projetos, artigos

def busca_cnpq_id_citacao(projetos, artigos, pesquisadores):
    '''
    Busca os CNPq IDs dos pesquisadores para preencher os dados faltantes nas bases de projetos e artigos usando nomes para citação.
    Args:
        projetos (pd.DataFrame): DataFrame com os dados dos projetos.
        artigos (pd.DataFrame): DataFrame com os dados dos artigos.
        pesquisadores (pd.DataFrame): DataFrame com os dados dos pesquisadores.
    Returns:
        pd.DataFrame, pd.DataFrame: DataFrames atualizados de projetos e artigos com os CNPq IDs preenchidos.
    '''
    citacao_id_map = {}
    for _, row in pesquisadores.iterrows():
        for nome_citacao in row['nomes_em_citacoes']:
            citacao_id_map[nome_citacao] = row['cnpq_id']
    
    projetos['cnpq_id'] = projetos.apply(
        lambda row: citacao_id_map.get(row['citacao_nome'], row['cnpq_id']),
        axis=1
    )

    artigos['cnpq_id'] = artigos.apply(
        lambda row: citacao_id_map.get(row['autor_citacao'], row['cnpq_id']),
        axis=1
    )
    return projetos, artigos

def processar_curriculos(folder_path):
    '''
    Processa todos os currículos na pasta especificada e salva os dados extraídos em arquivos PARQUET.
    Args:
        folder_path (str): Caminho para a pasta com os arquivos XML dos Currículos Lattes.
    '''
    print("Iniciando o processamento dos currículos...")
    pesquisadores = []
    universidades = []
    projetos = []
    projetos_unicos = []
    artigos = []
    artigos_unicos = []
    count_sucesso = 0
    count_falha = 0
    for filename in os.listdir(folder_path):
        if filename.endswith('.xml'):
            xml_file = os.path.join(folder_path, filename)
            try:
                pesquisador_data = extrair_dados_pesquisador(xml_file)
                pesquisadores.append(pesquisador_data)
                
                universidade_data = extrair_dados_universidade(xml_file)
                universidades.append(universidade_data)
                
                projetos_data, projetos_unicos_data = extrair_dados_projetos(xml_file)
                projetos.extend(projetos_data)
                projetos_unicos.extend(projetos_unicos_data)
                
                artigos_data, artigos_unicos_data = extrair_dados_artigos(xml_file)
                artigos.extend(artigos_data)
                artigos_unicos.extend(artigos_unicos_data)
                count_sucesso += 1
            except Exception as e:
                count_falha += 1
                print(f"Erro ao processar {filename}: {e}")
                # move os arquivos com erro para uma pasta separada
                # se não existir a pasta, cria
                erro_folder = r'curriculos_xmls.tar\xml_erros'
                if not os.path.exists(erro_folder):
                    os.makedirs(erro_folder)
                os.rename(xml_file, os.path.join(erro_folder, filename))
        
    df_pesquisadores = pd.DataFrame(pesquisadores)
    df_universidades = pd.DataFrame(universidades)
    df_projetos = pd.DataFrame(projetos)
    df_projetos_unicos = pd.DataFrame(projetos_unicos)
    df_artigos = pd.DataFrame(artigos)
    df_artigos_unicos = pd.DataFrame(artigos_unicos)
    
    print("Processamento concluído. Arquivos salvos na pasta 'db'.")
    print(f"Arquivos processados com sucesso: {count_sucesso}")
    print(f"Arquivos com falha no processamento: {count_falha}")
    print(f'Porcentual de sucesso: {count_sucesso / (count_sucesso + count_falha) * 100:.2f}%')
    return df_pesquisadores, df_universidades, df_projetos, df_projetos_unicos, df_artigos, df_artigos_unicos

def processa_dataframes(df_pesquisadores, df_universidades, df_projetos, df_projetos_unicos, df_artigos, df_artigos_unicos):
    df_projetos, df_artigos = busca_cnpq_id_nome(df_projetos, df_artigos, df_pesquisadores)
    df_projetos, df_artigos = busca_cnpq_id_citacao(df_projetos, df_artigos, df_pesquisadores)

    df_pesquisadores = df_pesquisadores.drop_duplicates(subset=['cnpq_id'])
    df_universidades = df_universidades.drop_duplicates(subset=['codigo_universidade'])
    df_projetos = df_projetos.drop_duplicates(subset=['hash_projeto', 'cnpq_id', 'nome_integrante'])
    df_projetos_unicos = df_projetos_unicos.drop_duplicates(subset=['hash_projeto', 'membros'])
    df_artigos = df_artigos.drop_duplicates(subset=['hash_artigo', 'cnpq_id', 'autor_nome'])
    df_artigos_unicos = df_artigos_unicos.drop_duplicates(subset=['hash_artigo', 'autores'])

    df_pesquisadores['ultima_atualizacao'] = pd.to_datetime(df_pesquisadores['ultima_atualizacao'], format='%d%m%Y', errors='coerce')
    df_projetos['ano_inicio'] = pd.to_numeric(df_projetos['ano_inicio'], errors='coerce').fillna(0).astype('int')
    df_projetos['ano_fim'] = pd.to_numeric(df_projetos['ano_fim'], errors='coerce').fillna(0).astype('int')
    df_projetos_unicos['ano_inicio'] = pd.to_numeric(df_projetos_unicos['ano_inicio'], errors='coerce').fillna(0).astype('int')
    df_projetos_unicos['ano_fim'] = pd.to_numeric(df_projetos_unicos['ano_fim'], errors='coerce').fillna(0).astype('int')
    df_artigos['ano_publicacao'] = pd.to_numeric(df_artigos['ano_publicacao'], errors='coerce').fillna(0).astype('int')
    df_artigos_unicos['ano_publicacao'] = pd.to_numeric(df_artigos_unicos['ano_publicacao'], errors='coerce').fillna(0).astype('int')

    df_projetos = df_projetos[df_projetos['ano_inicio'] >= 2020]
    df_projetos_unicos = df_projetos_unicos[df_projetos_unicos['ano_inicio'] >= 2020]
    df_artigos = df_artigos[df_artigos['ano_publicacao'] >= 2020]
    df_artigos_unicos = df_artigos_unicos[df_artigos_unicos['ano_publicacao'] >= 2020]
    return df_pesquisadores, df_universidades, df_projetos, df_projetos_unicos, df_artigos, df_artigos_unicos

def criar_embeddings(df_pesquisadores, df_projetos_unicos, df_artigos_unicos):
    df_pesquisadores['embedding'] = df_pesquisadores.apply(
        lambda row: embed_fn(
            title="processa pesquisadores",
            text=row['resumo_cv'],
            client=CLIENT
        ),
        axis=1
    )

    df_projetos_unicos['embedding'] = df_projetos_unicos.apply(
        lambda row: embed_fn(
            title="processa projetos",
            text=row['frase_projeto'],
            client=CLIENT
        ),
        axis=1
    )

    df_artigos_unicos['embedding'] = df_artigos_unicos.apply(
        lambda row: embed_fn(
            title="processa artigos",
            text=row['frase_artigo'],
            client=CLIENT
        ),
        axis=1
    )
    return df_pesquisadores, df_projetos_unicos, df_artigos_unicos

def salvar_dataframes_parquet(df_pesquisadores, df_universidades, df_projetos, df_projetos_unicos, df_artigos, df_artigos_unicos):
    if not os.path.exists('db'):
        os.makedirs('db')
    
    df_pesquisadores.to_parquet('db/pesquisadores.parquet', index=False)
    df_universidades.to_parquet('db/universidades.parquet', index=False)
    df_projetos.to_parquet('db/projetos.parquet', index=False)
    df_projetos_unicos.to_parquet('db/projetos_unicos.parquet', index=False)
    df_artigos.to_parquet('db/artigos.parquet', index=False)
    df_artigos_unicos.to_parquet('db/artigos_unicos.parquet', index=False)
    return

def main():
    df_pesquisadores, df_universidades, df_projetos, df_projetos_unicos, df_artigos, df_artigos_unicos = processar_curriculos(FOLDER_PATH)
    df_pesquisadores, df_universidades, df_projetos, df_projetos_unicos, df_artigos, df_artigos_unicos = processa_dataframes(
        df_pesquisadores,
        df_universidades,
        df_projetos,
        df_projetos_unicos,
        df_artigos,
        df_artigos_unicos
    )

    df_pesquisadores, df_projetos_unicos, df_artigos_unicos = criar_embeddings(
        df_pesquisadores,
        df_projetos_unicos,
        df_artigos_unicos
    )

    salvar_dataframes_parquet(
        df_pesquisadores,
        df_universidades,
        df_projetos,
        df_projetos_unicos,
        df_artigos,
        df_artigos_unicos
    )

if __name__ == "__main__":
    main()