# matching.py
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from preprocess import clean_resume
import matplotlib.pyplot as plt
import seaborn as sns

class ResumeMatcher:
    def __init__(self, n_clusters=5):
        self.vectorizer = TfidfVectorizer(
            max_features=3000, 
            ngram_range=(1, 2),
            stop_words='english',
            min_df=2,
            max_df=0.8
        )
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)

    def load_data_custom(self, filepath):
        """Caricamento manuale del CSV"""
        import csv
        from tqdm import tqdm
        
        data = []
        with open(filepath, 'r', encoding='latin-1') as f:
            reader = csv.reader(f, quotechar='"')
            header = next(reader)  # Salta l'header
            
            for i, row in tqdm(enumerate(reader), desc="Lettura CSV"):
                if len(row) >= 2:  # Deve avere almeno 2 colonne
                    data.append({
                        'Category': row[0],
                        'Resume': row[1]
                    })
                else:
                    print(f"Riga {i+2} malformata: {row}")
        
        df = pd.DataFrame(data)
        print(f"✅ Caricati {len(df)} righe su {i+1} totali")
        
        # AGGIUNGI QUESTA PARTE MANCANTE:
        print("Applicando preprocessing...")
        df['Cleaned_Resume'] = df['Resume'].apply(clean_resume)
        
        # Filtraggio meno aggressivo
        df = df[df['Cleaned_Resume'].str.len() > 10]
        
        print(f"   Dataset finale: {len(df)} righe")
        
        return df

    def load_data(self, filepath):
        """Carica il dataset con il formato corretto"""
        # USA engine='python' e quotechar
        df = pd.read_csv(filepath, 
                        encoding='latin-1',
                        engine='python',
                        quotechar='"',
                        on_bad_lines='warn')
        
        print(f"✅ Dataset caricato correttamente: {len(df)} righe")
        print(f"   Colonne: {list(df.columns)}")
        
        # Controlla se ci sono problemi
        print(f"   Valori nulli: {df.isnull().sum().to_dict()}")
        
        # Rimuovi righe con valori nulli
        df = df.dropna()
        print(f"   Dataset dopo rimozione nulli: {len(df)} righe")
        
        # Applica preprocessing
        df['Cleaned_Resume'] = df['Resume'].apply(clean_resume)
        
        # Filtraggio meno aggressivo
        df = df[df['Cleaned_Resume'].str.len() > 10]
        
        print(f"   Dataset finale: {len(df)} righe")
        
        return df
    
    def train_model(self, df):
        """Addestra il modello di clustering"""
        # Crea la matrice TF-IDF
        tfidf_matrix = self.vectorizer.fit_transform(df['Cleaned_Resume'])
        print(f"Matrice TF-IDF creata: {tfidf_matrix.shape}")
        
        # Clustering
        clusters = self.kmeans.fit_predict(tfidf_matrix)
        df['Cluster'] = clusters
        
        print("Clustering completato!")
        print("Distribuzione cluster:")
        print(df['Cluster'].value_counts())
        
        return tfidf_matrix, df
    
    def define_job_keywords(self, job_title):
        """Definisce le keyword importanti per ogni posizione lavorativa"""
        job_keywords = {
            # Categorie esistenti
            'data scientist': [
                'machine learning', 'python', 'r', 'sql', 'statistics', 'data science',
                'deep learning', 'tensorflow', 'pytorch', 'data analysis', 'scikit learn',
                'natural language processing', 'nlp', 'computer vision', 'big data',
                'hadoop', 'spark', 'tableau', 'power bi', 'pandas', 'numpy', 'data mining',
                'predictive modeling', 'neural network', 'artificial intelligence', 'ai',
                'regression', 'classification', 'clustering', 'data visualization',
                'keras', 'xgboost', 'random forest', 'svm', 'supervised learning',
                'unsupervised learning', 'feature engineering', 'model deployment'
            ],
            'data analyst': [
                'sql', 'excel', 'tableau', 'power bi', 'python', 'r',
                'data visualization', 'statistics', 'data cleaning',
                'reporting', 'dashboard', 'business intelligence',
                'data mining', 'etl', 'data warehouse', 'kpi',
                'report', 'analytics'
            ],
            'software engineer': [
                'python', 'java', 'javascript', 'c++', 'sql', 'nosql',
                'git', 'docker', 'kubernetes', 'aws', 'azure', 'agile',
                'ci/cd', 'rest api', 'microservices', 'linux', 'testing',
                'software development', 'backend', 'frontend', 'fullstack'
            ],
            'web developer': [
                'javascript', 'html', 'css', 'react', 'angular', 'vue',
                'node.js', 'php', 'python', 'java', 'sql', 'mongodb',
                'responsive design', 'api', 'git', 'web development',
                'frontend', 'backend', 'fullstack'
            ],
            'machine learning engineer': [
                'machine learning', 'deep learning', 'python', 'tensorflow',
                'pytorch', 'neural networks', 'computer vision', 'nlp',
                'scikit learn', 'data preprocessing', 'model deployment',
                'mlops', 'aws', 'azure', 'docker', 'kubernetes'
            ],
            
            'hr': [
                'human resources', 'hr', 'recruitment', 'talent acquisition',
                'employee relations', 'training', 'development', 'compensation',
                'benefits', 'performance management', 'onboarding', 'interviewing',
                'hiring', 'recruiter', 'hr policies', 'workforce planning'
            ],
            'advocate': [
                'law', 'legal', 'advocacy', 'court', 'litigation', 'attorney',
                'lawyer', 'legal research', 'case management', 'client counseling',
                'legal documents', 'dispute resolution', 'contract law',
                'civil law', 'criminal law', 'legal advice'
            ],
            'arts': [
                'design', 'creative', 'art', 'graphic design', 'photography',
                'illustration', 'painting', 'drawing', 'visual arts',
                'digital art', 'fine arts', 'creative design', 'artistic',
                'multimedia', 'animation', 'video editing'
            ],
            'web designing': [
                'web design', 'ui', 'ux', 'user interface', 'user experience',
                'html', 'css', 'javascript', 'responsive design', 'wireframing',
                'prototyping', 'adobe photoshop', 'adobe illustrator', 'figma',
                'sketch', 'frontend design', 'visual design'
            ],
            'mechanical engineer': [
                'mechanical engineering', 'cad', 'solidworks', 'autocad',
                'manufacturing', 'design', 'thermodynamics', 'mechanics',
                'materials', 'product development', 'fea', 'cfd',
                'prototyping', 'machine design', 'HVAC'
            ],
            'sales': [
                'sales', 'business development', 'account management',
                'customer acquisition', 'revenue generation', 'negotiation',
                'client relationship', 'sales strategy', 'market penetration',
                'sales targets', 'b2b sales', 'b2c sales', 'lead generation',
                'closing deals', 'sales funnel'
            ],
            'health and fitness': [
                'health', 'fitness', 'nutrition', 'wellness', 'personal training',
                'exercise', 'yoga', 'meditation', 'diet', 'weight management',
                'physical therapy', 'sports nutrition', 'health coaching',
                'fitness assessment', 'group fitness'
            ],
            'civil engineer': [
                'civil engineering', 'structural design', 'construction',
                'project management', 'autocad', 'revit', 'staad pro',
                'site supervision', 'infrastructure', 'building codes',
                'surveying', 'concrete', 'steel', 'foundation design'
            ],
            'java developer': [
                'java', 'spring', 'hibernate', 'j2ee', 'servlets', 'jsp',
                'jpa', 'spring boot', 'microservices', 'rest api',
                'maven', 'gradle', 'multithreading', 'collections',
                'java ee', 'spring framework'
            ],
            'business analyst': [
                'business analysis', 'requirements gathering', 'process modeling',
                'use cases', 'user stories', 'uml', 'bpmn', 'swot analysis',
                'gap analysis', 'stakeholder management', 'project documentation',
                'functional specifications', 'business process', 'data analysis'
            ],
            'sap developer': [
                'sap', 'abap', 'sap hana', 'sap fico', 'sap mm', 'sap sd',
                'sap basis', 'sap bw', 'sap pi', 'sap workflow', 'bapi',
                'idoc', 'ale', 'sap netweaver', 'sap implementation'
            ],
            'automation testing': [
                'automation testing', 'selenium', 'testng', 'junit', 'cucumber',
                'appium', 'rest assured', 'jenkins', 'continuous testing',
                'test automation', 'qa automation', 'performance testing',
                'load testing', 'test scripts'
            ],
            'electrical engineering': [
                'electrical engineering', 'power systems', 'circuit design',
                'matlab', 'simulink', 'plc', 'scada', 'embedded systems',
                'arduino', 'raspberry pi', 'control systems', 'electronics',
                'power electronics', 'transformers', 'switchgear'
            ],
            'operations manager': [
                'operations management', 'supply chain', 'logistics',
                'process improvement', 'six sigma', 'lean manufacturing',
                'inventory management', 'vendor management', 'team leadership',
                'kpi monitoring', 'operational efficiency', 'budget management',
                'strategic planning'
            ],
            'python developer': [
                'python', 'django', 'flask', 'fastapi', 'rest api', 'postgresql',
                'mongodb', 'sqlalchemy', 'celery', 'redis', 'aws', 'docker',
                'git', 'unit testing', 'oop', 'data structures'
            ],
            'devops engineer': [
                'devops', 'aws', 'azure', 'gcp', 'docker', 'kubernetes',
                'jenkins', 'gitlab', 'ansible', 'terraform', 'ci/cd',
                'infrastructure as code', 'monitoring', 'logging', 'cloudformation'
            ],
            'network security engineer': [
                'network security', 'cybersecurity', 'firewall', 'vpn', 'ids',
                'ips', 'siem', 'soc', 'penetration testing', 'vulnerability assessment',
                'cisco', 'palo alto', 'fortinet', 'encryption', 'authentication'
            ],
            'pmo': [
                'project management', 'pmo', 'project coordination', 'agile',
                'scrum', 'kanban', 'project planning', 'risk management',
                'stakeholder management', 'resource allocation', 'budget management',
                'project documentation', 'status reporting', 'jira', 'confluence'
            ],
            'database': [
                'database', 'sql', 'oracle', 'mysql', 'postgresql', 'mongodb',
                'redis', 'database design', 'query optimization', 'indexing',
                'stored procedures', 'data modeling', 'etl', 'data warehouse',
                'database administration'
            ],
            'hadoop': [
                'hadoop', 'hdfs', 'mapreduce', 'hive', 'pig', 'hbase',
                'spark', 'kafka', 'big data', 'data processing', 'cluster management',
                'yarn', 'zookeeper', 'nosql', 'data lake'
            ],
            'etl developer': [
                'etl', 'extract transform load', 'data integration', 'informatica',
                'talend', 'ssis', 'data warehouse', 'data pipeline', 'data migration',
                'data quality', 'data profiling', 'sql', 'python', 'shell scripting'
            ],
            'dotnet developer': [
                'c#', '.net', 'asp.net', 'mvc', 'entity framework', 'sql server',
                'web api', 'wpf', 'winforms', 'linq', 'visual studio', 'iis',
                'azure', 'rest api', 'dependency injection'
            ],
            'blockchain': [
                'blockchain', 'ethereum', 'smart contracts', 'solidity',
                'cryptocurrency', 'bitcoin', 'hyperledger', 'web3', 'nft',
                'defi', 'distributed ledger', 'consensus algorithms',
                'cryptography', 'tokenization'
            ],
            'testing': [
                'software testing', 'manual testing', 'test cases', 'test plans',
                'defect tracking', 'quality assurance', 'qa', 'regression testing',
                'integration testing', 'system testing', 'user acceptance testing',
                'test management', 'jira', 'quality center'
            ]
        }
        
        return job_keywords.get(job_title.lower(), [])
    
    def calculate_score(self, resume_text, job_title):
        """Calcola il punteggio per un CV rispetto a una posizione lavorativa - VERSIONE MIGLIORATA"""
        # Pulisci il testo
        cleaned_text = clean_resume(resume_text)
        
        if len(cleaned_text) < 50:
            return 0, 0, 0, 0
        
        # Trasforma in vettore TF-IDF
        resume_vector = self.vectorizer.transform([cleaned_text])
        
        # 1. KEYWORD MATCHING (0-6 punti) - MIGLIORATO
        keywords = self.define_job_keywords(job_title)
        keyword_score = 0
        
        # Pesi personalizzati per keyword più importanti
        keyword_weights = {
            # Per Data Scientist
            'python': 1.5, 'machine learning': 1.5, 'data science': 1.5,
            'sql': 1.3, 'statistics': 1.3, 'tensorflow': 1.3, 'pytorch': 1.3,
            'deep learning': 1.3, 'data analysis': 1.2, 'scikit learn': 1.2,
            
            # Per altre posizioni
            'java': 1.5, 'spring': 1.3, 'javascript': 1.5, 'react': 1.3,
            'aws': 1.3, 'docker': 1.3, 'kubernetes': 1.3, 'devops': 1.5
        }
        
        for keyword in keywords:
            if keyword in cleaned_text:
                # Usa peso personalizzato se disponibile, altrimenti 1
                weight = keyword_weights.get(keyword, 1.0)
                keyword_score += weight
        
        # Normalizza considerando il peso massimo possibile
        if keywords:
            max_possible_score = sum(keyword_weights.get(k, 1.0) for k in keywords[:15])  # Prime 15 keyword
            keyword_score = min(6, (keyword_score / max(1, max_possible_score)) * 6)
        else:
            keyword_score = 0
        
        # 2. CLUSTER COHERENCE (0-2 punti) - MIGLIORATO
        try:
            cluster_pred = self.kmeans.predict(resume_vector)[0]
            
            # Calcola la distanza dal centroide del cluster
            cluster_distances = self.kmeans.transform(resume_vector)
            min_distance = np.min(cluster_distances)
            
            # Assegna punteggio in base alla vicinanza al centroide
            # (più vicino = punteggio più alto)
            if min_distance < 0.3:  # Molto vicino al centroide
                cluster_score = 2.0
            elif min_distance < 0.7:  # Vicino al centroide
                cluster_score = 1.5
            elif min_distance < 1.2:  # Moderatamente vicino
                cluster_score = 1.0
            else:  # Lontano dal centroide
                cluster_score = 0.5
                
        except Exception as e:
            print(f"Errore nel calcolo cluster: {e}")
            cluster_score = 1.0
        
        # 3. TF-IDF OVERALL SCORE (0-2 punti) - MIGLIORATO
        try:
            tfidf_array = resume_vector.toarray()
            
            # OPZIONE 1: Usa la norma L2 del vettore (più robusta)
            tfidf_norm = np.linalg.norm(tfidf_array)
            
            # OPZIONE 2: Media dei valori non-zero
            non_zero_values = tfidf_array[tfidf_array > 0]
            if len(non_zero_values) > 0:
                tfidf_mean = np.mean(non_zero_values)
            else:
                tfidf_mean = 0
            
            # Combina entrambi gli approcci per un punteggio più stabile
            combined_tfidf = (tfidf_norm * 0.7) + (tfidf_mean * 0.3)
            tfidf_score = min(2, combined_tfidf * 3.0)  # Scala appropriatamente
            
        except Exception as e:
            print(f"Errore nel calcolo TF-IDF: {e}")
            tfidf_score = 1.0
        
        # 4. BONUS: Coerenza categoria (se disponibile)
        category_bonus = 0
        if hasattr(self, 'cluster_names') and 'Category' in resume_text:
            # Se il cluster ha un nome e corrisponde alla categoria del CV
            cluster_name = self.cluster_names.get(cluster_pred, "").lower()
            if cluster_name in resume_text.lower():
                category_bonus = 0.5
        
        # Calcola punteggio totale
        total_score = keyword_score + cluster_score + tfidf_score + category_bonus
        
        return min(10, total_score), keyword_score, cluster_score, tfidf_score
    
    def rank_resumes(self, df, job_title, top_n=10):
        """Classifica i CV per una specifica posizione lavorativa"""
        scores = []
        
        for idx, row in df.iterrows():
            score, keyword_score, cluster_score, tfidf_score = self.calculate_score(
                row['Resume'], job_title
            )
            scores.append({
                'Index': idx,
                'Score': round(score, 2),
                'Keyword_Score': round(keyword_score, 2),
                'Cluster_Score': round(cluster_score, 2),
                'TFIDF_Score': round(tfidf_score, 2),
                'Category': row.get('Category', 'N/A'),
                'Resume_Preview': row['Resume'][:150] + '...' if len(row['Resume']) > 150 else row['Resume']
            })
        
        # Ordina per punteggio
        scores_df = pd.DataFrame(scores)
        scores_df = scores_df.sort_values('Score', ascending=False).head(top_n)
        
        return scores_df

    def analyze_clusters(self, df):
        """Analizza i cluster per capire cosa rappresentano"""
        cluster_analysis = {}
        
        for cluster_id in sorted(df['Cluster'].unique()):
            cluster_docs = df[df['Cluster'] == cluster_id]['Cleaned_Resume']
            all_text = ' '.join(cluster_docs.tolist())
            
            # Trova le parole più frequenti nel cluster
            words = all_text.split()
            word_freq = pd.Series(words).value_counts().head(10)
            
            cluster_analysis[cluster_id] = {
                'size': len(cluster_docs),
                'top_keywords': word_freq.index.tolist(),
                'keyword_freq': word_freq.values.tolist()
            }
        
        return cluster_analysis
    
    def analyze_clusters_detailed(self, df):
        """Analisi dettagliata dei cluster con naming automatico"""
        cluster_analysis = {}
        
        for cluster_id in sorted(df['Cluster'].unique()):
            cluster_docs = df[df['Cluster'] == cluster_id]
            
            # Testo completo del cluster
            all_text = ' '.join(cluster_docs['Cleaned_Resume'].tolist())
            
            # Trova le parole più significative
            words = all_text.split()
            word_freq = pd.Series(words).value_counts().head(15)
            
            # Calcola le categorie più comuni in questo cluster
            if 'Category' in df.columns:
                common_categories = cluster_docs['Category'].value_counts().head(3)
            else:
                common_categories = pd.Series()
            
            cluster_analysis[cluster_id] = {
                'size': len(cluster_docs),
                'top_keywords': word_freq.index.tolist(),
                'common_categories': common_categories.index.tolist() if not common_categories.empty else [],
                'category_counts': common_categories.to_dict()
            }
        
        return cluster_analysis

    def name_clusters(self, cluster_analysis):
        """Assegna nomi significativi ai cluster basati sul contenuto"""
        cluster_names = {}
        
        # Mappa keyword -> nome categoria
        keyword_to_category = {
            'data': 'Data Science',
            'python': 'Python Developer',
            'java': 'Java Developer',
            'sql': 'Database',
            'hadoop': 'Hadoop',
            'testing': 'Testing',
            'network': 'Network Security',
            'devops': 'DevOps',
            'web': 'Web Designing',
            'design': 'Web Designing',
            'hr': 'HR',
            'human': 'HR',
            'sales': 'Sales',
            'business': 'Business Analyst',
            'analysis': 'Business Analyst',
            'mechanical': 'Mechanical Engineer',
            'civil': 'Civil Engineer',
            'electrical': 'Electrical Engineering',
            'health': 'Health and fitness',
            'fitness': 'Health and fitness',
            'blockchain': 'Blockchain',
            'cloud': 'DevOps',
            'docker': 'DevOps',
            'kubernetes': 'DevOps'
        }
        
        for cluster_id, info in cluster_analysis.items():
            # Prova a matchare le keyword con categorie
            assigned_name = None
            for keyword in info['top_keywords']:
                if keyword in keyword_to_category:
                    assigned_name = keyword_to_category[keyword]
                    break
            
            # Se non trovato, usa la categoria più comune o keyword principale
            if not assigned_name:
                if info['common_categories']:
                    assigned_name = info['common_categories'][0]
                else:
                    assigned_name = f"Cluster_{cluster_id}"
            
            cluster_names[cluster_id] = assigned_name
        
        return cluster_names
    
    def plot_clusters_categories(self, df, cluster_names):
        """Visualizzazione stile immagine con categorie - solo salvataggio"""
        # Conta CV per categoria di cluster
        cluster_counts = df['Cluster'].value_counts()
        cluster_categories = [cluster_names.get(cluster_id, f"Cluster_{cluster_id}") 
                            for cluster_id in cluster_counts.index]
        
        # Crea dataframe per plotting
        plot_data = pd.DataFrame({
            'Cluster': cluster_counts.index,
            'Category': cluster_categories,
            'Count': cluster_counts.values
        }).sort_values('Count', ascending=False)
        
        # Plot
        plt.figure(figsize=(14, 10))
        bars = plt.barh(plot_data['Category'], plot_data['Count'], color='skyblue')
        plt.xlabel('Number of Resumes')
        plt.title('Resume Distribution by Professional Categories')
        plt.gca().invert_yaxis()  # Categoria con più CV in alto
        
        # Rimuovi i numeri dalle barre (commenta questa sezione)
        # for bar, count in zip(bars, plot_data['Count']):
        #     plt.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2, 
        #             f'{count}', va='center')
        
        plt.tight_layout()
        plt.savefig('resume_categories_clustering.png', dpi=300, bbox_inches='tight')
        plt.close()  # Chiudi la figura senza mostrarla
    

    def plot_clusters(self, df):
        """Crea un grafico della distribuzione dei cluster"""
        plt.figure(figsize=(10, 6))
        sns.countplot(x='Cluster', data=df, hue='Cluster', palette='viridis', legend=False)
        plt.title('Distribuzione dei CV nei cluster')
        plt.xlabel('Cluster')
        plt.ylabel('Numero di CV')
        plt.tight_layout()
        plt.savefig('cluster_distribution.png')
        plt.close()  # CHIUDI la figura invece di mostrarla
        # Rimuovi plt.show() per evitare il blocco

def analyze_preprocessing(df):
    """Analizza l'effetto del preprocessing sui CV"""
    print("\n🔍 Analisi preprocessing:")
    print("=" * 50)
        
    # Prendi alcuni CV campione
    sample_cv = df['Resume'].iloc[0]
    cleaned_cv = clean_resume(sample_cv)
        
    print("CV originale (prime 200 caratteri):")
    print(sample_cv[:200] + "...")
    print(f"\nLunghezza originale: {len(sample_cv)} caratteri")
        
    print("\nCV pulito (prime 200 caratteri):")
    print(cleaned_cv[:200] + "..." if len(cleaned_cv) > 200 else cleaned_cv)
    print(f"Lunghezza pulita: {len(cleaned_cv)} caratteri")
    print(f"Rapporto di compressione: {len(cleaned_cv)/len(sample_cv)*100:.1f}%")
        
    # Conta parole
    original_words = len(sample_cv.split())
    cleaned_words = len(cleaned_cv.split())
    print(f"Parole originali: {original_words}, Parole pulite: {cleaned_words}")
        
    return len(cleaned_cv)

def advanced_csv_analysis(filepath):
    """Analisi avanzata del file CSV"""
    print("🔍 ANALISI AVANZATA DEL FILE CSV")
    
    # 1. Leggi come testo puro
    with open(filepath, 'r', encoding='latin-1') as f:
        lines = f.readlines()
    
    print(f"Righe totali nel file: {len(lines)}")
    print(f"Prima riga (header): {lines[0][:100]}...")
    print(f"Seconda riga (dati): {lines[1][:100]}...")
    
    # 2. Conta i delimiter per riga
    import csv
    delimiter_counts = []
    for i, line in enumerate(lines[:5]):  # Prime 5 righe
        sniffer = csv.Sniffer()
        dialect = sniffer.sniff(line)
        delimiter_counts.append(line.count(dialect.delimiter))
        print(f"Riga {i+1}: delimiter '{dialect.delimiter}', count: {line.count(dialect.delimiter)}")
    
    # 3. Prova diversi delimitatori
    delimiters = [',', '\t', ';', '|']
    for delimiter in delimiters:
        try:
            df = pd.read_csv(filepath, encoding='latin-1', delimiter=delimiter, nrows=5)
            print(f"✅ Delimiter '{delimiter}': {len(df)} colonne trovate")
            print(f"   Colonne: {list(df.columns)}")
        except Exception as e:
            print(f"❌ Delimiter '{delimiter}' fallito: {e}")
    
    return lines

def debug_csv_structure(filepath):
    """Analisi approfondita della struttura del CSV"""
    print("🔍 ANALISI APPROFONDITA STRUTTURA CSV")
    
    with open(filepath, 'r', encoding='latin-1') as f:
        lines = f.readlines()
    
    print(f"Righe totali nel file: {len(lines)}")
    
    # Analizza le prime 10 righe
    print("\n--- PRIME 10 RIGHE ---")
    for i, line in enumerate(lines[:10]):
        print(f"Riga {i+1}: {repr(line[:100])}")  # repr mostra caratteri speciali
    
    # Cerca problemi
    print("\n--- ANALISI PROBLEMI ---")
    valid_rows = 0
    for i, line in enumerate(lines):
        if line.strip():  # Se la riga non è vuota
            if line.count(',') >= 1:  # Almeno una virgola
                valid_rows += 1
            else:
                print(f"Riga {i+1} senza virgole: {repr(line[:50])}")
        else:
            print(f"Riga {i+1} vuota")
    
    print(f"Righe valide trovate: {valid_rows}")
    
    # Prova a parsare manualmente
    print("\n--- PARSING MANUALE ---")
    import csv
    from io import StringIO
    
    data = []
    for i, line in enumerate(lines[:100]):  # Solo prime 100 per test
        try:
            # Usa StringIO per simulare file
            fake_file = StringIO(line)
            reader = csv.reader(fake_file, quotechar='"')
            row = next(reader)
            if len(row) >= 2:
                data.append(row)
                if i < 5:  # Mostra prime 5 righe parsate
                    print(f"Riga {i+1} parsata: {row[0]} | {row[1][:30]}...")
            else:
                print(f"Riga {i+1} malformata: {row}")
        except Exception as e:
            print(f"Errore riga {i+1}: {e} | Contenuto: {repr(line[:50])}")
    
    return len(data)

def main():
    print("=== RESUME MATCHING SYSTEM ===")
    
    # Usa più cluster per categorie dettagliate
    matcher = ResumeMatcher(n_clusters=24)
    
    df = matcher.load_data("datasetResume.csv")
    tfidf_matrix, df_with_clusters = matcher.train_model(df)
    
    # Analisi dettagliata
    cluster_info = matcher.analyze_clusters_detailed(df_with_clusters)
    cluster_names = matcher.name_clusters(cluster_info)
    
    print("\n📊 CLUSTER CATEGORIES:")
    print("=" * 50)
    for cluster_id, name in cluster_names.items():
        info = cluster_info[cluster_id]
        print(f"{name:25s} ({info['size']:3d} CV) - Keywords: {', '.join(info['top_keywords'][:3])}")
    
    # Visualizzazione stile immagine
    matcher.plot_clusters_categories(df_with_clusters, cluster_names)
    
    # Menu interattivo
    while True:
        print("\n" + "="*50)
        print("MENU PRINCIPALE")
        print("="*50)
        print("1. Cerca candidati per una posizione")
        print("2. Mostra informazioni dettagliate sui cluster")
        print("3. Esci")
        
        scelta = input("\nScegli un'opzione (1-3): ").strip()
        
        if scelta == '1':
            print("\n🏢 Posizioni disponibili:")
            positions = [
                "Data Scientist", "Data Analyst", "Software Engineer", "Web Developer",
                "Machine Learning Engineer", "HR", "Advocate", "Arts", "Web Designing",
                "Mechanical Engineer", "Sales", "Health and Fitness", "Civil Engineer",
                "Java Developer", "Business Analyst", "SAP Developer", "Automation Testing",
                "Electrical Engineering", "Operations Manager", "Python Developer",
                "DevOps Engineer", "Network Security Engineer", "PMO", "Database",
                "Hadoop", "ETL Developer", "DotNet Developer", "Blockchain", "Testing"
            ]
            
            for i, pos in enumerate(positions):
                if i % 3 == 0 and i > 0:
                    print()
                print(f"   - {pos}", end="")
                if (i + 1) % 3 != 0 and i != len(positions) - 1:
                    print(" | ", end="")
            
            job_title = input("\n\nInserisci la posizione lavorativa: ").strip()
            
            if job_title:
                try:
                    top_n = int(input("Quanti candidati vuoi visualizzare? ").strip())
                except:
                    top_n = 10
                    print("Usando valore predefinito: 10 candidati")
                
                print(f"\n🔍 Ricerca candidati per: {job_title}")
                top_candidates = matcher.rank_resumes(df_with_clusters, job_title, top_n)
                
                if len(top_candidates) > 0:
                    print(f"\n🏆 Top {len(top_candidates)} candidati per {job_title}:")
                    print("="*100)
                    for idx, row in top_candidates.iterrows():
                        print(f"\n#{idx+1:2d}. Score: {row['Score']}/10 "
                              f"(Keywords: {row['Keyword_Score']}/6, "
                              f"Cluster: {row['Cluster_Score']}/2, "
                              f"TF-IDF: {row['TFIDF_Score']}/2)")
                        print(f"   Categoria: {row['Category']}")
                        print(f"   Anteprima: {row['Resume_Preview']}")
                        print("-" * 100)
                else:
                    print("\n❌ Nessun candidato trovato per questa posizione.")
            
        elif scelta == '2':
            print("\n📋 INFORMAZIONI DETTAGLIATE CLUSTER:")
            print("=" * 80)
            for cluster_id, name in cluster_names.items():
                info = cluster_info[cluster_id]
                print(f"\n🔹 {name} (Cluster {cluster_id}, {info['size']} CV)")
                print(f"   Top keywords: {', '.join(info['top_keywords'][:8])}")
                if info['common_categories']:
                    print(f"   Categorie comuni: {', '.join(info['common_categories'])}")
                print()
        
        elif scelta == '3':
            print("\n👋 Arrivederci! Grazie per aver usato Resume Matching System.")
            break
            
        else:
            print("\n❌ Scelta non valida! Riprova.")

if __name__ == "__main__":
    main()