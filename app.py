from flask import Flask, render_template, request, jsonify
import os
import PyPDF2
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from werkzeug.utils import secure_filename
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'txt', 'pdf'}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('portuguese'))
    tokens = [token for token in tokens if token not in stop_words]
    tokens = [lemmatizer.lemmatize(token) for token in tokens]
    return ' '.join(tokens)

training_data = [
    # Exemplos PRODUTIVOS - Problemas e solicitações
    ("Preciso de ajuda com o sistema de login que não está funcionando", "Produtivo"),
    ("Estou enfrentando dificuldades para fazer login no sistema", "Produtivo"),
    ("Não consigo fazer login, recebo mensagem de credenciais inválidas", "Produtivo"),
    ("Problema com login no sistema há 2 dias", "Produtivo"),
    ("Solicito atualização sobre o status do meu pedido #12345", "Produtivo"),
    ("Encontrei um bug na funcionalidade de relatórios", "Produtivo"),
    ("Como posso resetar minha senha?", "Produtivo"),
    ("Preciso de suporte técnico urgente", "Produtivo"),
    ("Dúvida sobre como usar a nova funcionalidade", "Produtivo"),
    ("Erro ao fazer upload de arquivos", "Produtivo"),
    ("Solicitação de reembolso para pedido cancelado", "Produtivo"),
    ("Problema com a integração da API", "Produtivo"),
    ("Preciso de treinamento sobre o sistema", "Produtivo"),
    ("Como configurar notificações por email?", "Produtivo"),
    ("Solicito informações sobre prazos de entrega", "Produtivo"),
    ("Erro 500 ao acessar o painel administrativo", "Produtivo"),
    ("Preciso de ajuda para configurar webhook", "Produtivo"),
    ("Dúvida sobre cobrança na fatura", "Produtivo"),
    ("Já tentei resetar a senha e limpar o cache", "Produtivo"),
    ("O problema persiste há 2 dias e preciso acessar urgentemente", "Produtivo"),
    ("Sistema está lento e travando constantemente", "Produtivo"),
    ("Não consigo acessar minha conta, aparece erro 403", "Produtivo"),
    ("Preciso de ajuda para configurar a integração", "Produtivo"),
    ("Relatório não está sendo gerado corretamente", "Produtivo"),
    ("Dados foram perdidos após a atualização", "Produtivo"),
    ("Conta foi bloqueada sem motivo aparente", "Produtivo"),
    ("Cobrança incorreta na fatura do mês", "Produtivo"),
    ("Solicito cancelamento do serviço", "Produtivo"),
    ("Como faço para alterar minha senha?", "Produtivo"),
    ("Sistema não carrega no navegador Chrome", "Produtivo"),
    ("Preciso de documentação técnica", "Produtivo"),
    ("Erro ao processar pagamento", "Produtivo"),
    ("Como configurar notificações push?", "Produtivo"),
    ("Solicito informações sobre SLA", "Produtivo"),
    ("Problema com sincronização de dados", "Produtivo"),
    
    # Exemplos IMPRODUTIVOS - Elogios e agradecimentos
    ("Obrigado pelo excelente atendimento", "Improdutivo"),
    ("Parabéns pela equipe maravilhosa", "Improdutivo"),
    ("Feliz Natal e próspero ano novo", "Improdutivo"),
    ("Obrigada pela paciência e dedicação", "Improdutivo"),
    ("Agradeço pela rápida resposta", "Improdutivo"),
    ("Cumprimentos pela qualidade do produto", "Improdutivo"),
    ("Bom fim de semana para toda equipe", "Improdutivo"),
    ("Obrigado pelas informações enviadas", "Improdutivo"),
    ("Parabéns pelo aniversário da empresa", "Improdutivo"),
    ("Agradecimento pelo suporte prestado", "Improdutivo"),
    ("Desejo um ótimo feriado", "Improdutivo"),
    ("Obrigado pela cordialidade no atendimento", "Improdutivo"),
    ("Parabéns pelo lançamento do novo produto", "Improdutivo"),
    ("Agradeço pela gentileza da equipe", "Improdutivo"),
    ("Cumprimentos pela excelência do serviço", "Improdutivo"),
    ("Muito obrigado pelo atendimento de qualidade", "Improdutivo"),
    ("Parabéns pelo trabalho excelente da equipe", "Improdutivo"),
    ("Agradeço pela dedicação e profissionalismo", "Improdutivo"),
    ("Excelente produto, recomendo para todos", "Improdutivo"),
    ("Muito satisfeito com o serviço prestado", "Improdutivo"),
    ("Adorei a plataforma, muito intuitiva", "Improdutivo"),
    ("Fantástico atendimento, superou expectativas", "Improdutivo"),
    ("Perfeito! Continuarei sendo cliente", "Improdutivo"),
    ("Equipe nota 10, trabalho impecável", "Improdutivo"),
    ("Muito grato pela ajuda e suporte", "Improdutivo"),
    ("Feliz com a solução apresentada", "Improdutivo"),
    ("Gostei muito do produto, muito bom", "Improdutivo"),
    ("Sistema excelente, parabéns pela qualidade", "Improdutivo"),
    ("Atendimento de primeira, muito obrigado", "Improdutivo"),
    ("Produto fantástico, indicaria para amigos", "Improdutivo"),
    ("Muito bom trabalho, equipe competente", "Improdutivo"),
    ("Excelente serviço, continuarei usando", "Improdutivo"),
    ("Parabéns pela inovação e qualidade", "Improdutivo"),
    ("Agradeço pela parceria de longa data", "Improdutivo"),
    ("Muito satisfeita com o resultado", "Improdutivo"),
    ("Feedback positivo sobre o atendimento", "Improdutivo"),
    ("Impressionado com a eficiência da equipe", "Improdutivo"),
    ("Superou minhas expectativas completamente", "Improdutivo"),
    ("Recomendo o serviço para outras empresas", "Improdutivo"),
    ("Cliente fiel há anos, muito satisfeito", "Improdutivo"),
    ("Confiança total na equipe e no produto", "Improdutivo"),
    ("Parceria de sucesso, muito obrigado", "Improdutivo"),
    ("Equipe excelente, atendimento perfeito", "Improdutivo"),
    ("Serviço de qualidade, muito bom", "Improdutivo"),
    ("Solução excelente para nosso problema", "Improdutivo"),
    ("Resposta rápida e eficiente, parabéns", "Improdutivo"),
]

def train_classifier():
    texts = [data[0] for data in training_data]
    labels = [data[1] for data in training_data]
    processed_texts = [preprocess_text(text) for text in texts]
    
    classifier = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=1000, ngram_range=(1, 2))),
        ('clf', MultinomialNB())
    ])
    
    classifier.fit(processed_texts, labels)
    return classifier

classifier = train_classifier()

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def extract_text_from_pdf(file_path):
    text = ""
    try:
        with open(file_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page in pdf_reader.pages:
                text += page.extract_text()
    except Exception as e:
        print(f"Erro ao extrair texto do PDF: {e}")
    return text

def classify_email_with_ai(text):
    try:
        processed_text = preprocess_text(text)
        prediction = classifier.predict([processed_text])[0]
        confidence = classifier.predict_proba([processed_text])[0]
        
        # Obter a confiança máxima e a classe correspondente
        max_confidence = max(confidence)
        classes = classifier.classes_
        predicted_class = classes[confidence.argmax()]
        
        # Se a confiança for baixa, usar classificação por palavras-chave
        if max_confidence < 0.7:
            return classify_with_keywords(text)
        
        # Verificação adicional: se o modelo previu "Produtivo" mas há muitas palavras de elogio,
        # usar classificação por palavras-chave para confirmar
        if predicted_class == "Produtivo":
            keyword_result = classify_with_keywords(text)
            # Se as palavras-chave indicam improdutivo, usar esse resultado
            if keyword_result == "Improdutivo":
                return keyword_result
        
        return prediction
    except Exception as e:
        print(f"Erro na classificação: {e}")
        return classify_with_keywords(text)

def classify_with_keywords(text):
    # Palavras-chave que indicam problemas/solicitações (PRODUTIVO)
    productive_keywords = [
        'solicitação', 'suporte', 'problema', 'erro', 'ajuda', 'dúvida',
        'atualização', 'status', 'caso', 'ticket', 'urgente', 'importante',
        'prazo', 'deadline', 'projeto', 'tarefa', 'ação', 'resposta',
        'login', 'senha', 'acesso', 'autenticação', 'credenciais', 'dificuldades',
        'bug', 'falha', 'não funciona', 'não consigo', 'preciso', 'resolver',
        'finalizar', 'relatório', 'navegador', 'cache', 'resetar',
        'reclamação', 'reclamar', 'insatisfeito', 'insatisfeita', 'reclamacao',
        'demora', 'lento', 'lenta', 'travando', 'travou', 'congelou',
        'perdeu', 'perdeu dados', 'dados perdidos', 'corrompido', 'corrompida',
        'não carrega', 'não abre', 'não responde', 'timeout', 'erro 404',
        'erro 500', 'erro 403', 'forbidden', 'unauthorized', 'acesso negado',
        'conta bloqueada', 'conta suspensa', 'suspensão', 'bloqueio',
        'cobrança', 'fatura', 'pagamento', 'reembolso', 'cancelamento',
        'contrato', 'termos', 'política', 'procedimento', 'processo',
        'documentação', 'manual', 'tutorial', 'instrução', 'guia',
        'configuração', 'configurar', 'setup', 'instalação', 'instalar',
        'atualização', 'update', 'upgrade', 'versão', 'versao',
        'compatibilidade', 'requisito', 'especificação', 'especificacao',
        'sistema não', 'sistema está', 'sistema com', 'sistema travando',
        'sistema lento', 'sistema com erro', 'sistema com problema',
        'não está funcionando', 'não funciona', 'não carrega',
        'não abre', 'não responde'
    ]
    
    # Palavras-chave que indicam elogios/agradecimentos (IMPRODUTIVO)
    unproductive_keywords = [
        'obrigado', 'obrigada', 'parabéns', 'felicitações', 'agradecimento',
        'cumprimentos', 'saudações', 'fim de semana', 'feriado', 'férias',
        'social', 'pessoal', 'informação', 'divulgação', 'newsletter',
        'feliz natal', 'próspero ano novo', 'bom fim de semana',
        'muito bom', 'excelente', 'ótimo', 'ótima', 'maravilhoso', 'maravilhosa',
        'fantástico', 'fantástica', 'incrível', 'perfeito', 'perfeita',
        'adorei', 'amei', 'gostei muito', 'muito legal', 'show', 'top',
        'recomendo', 'indicaria', 'satisfeito', 'satisfeita', 'feliz',
        'bom trabalho', 'trabalho excelente', 'qualidade', 'qualidade excelente',
        'plataforma boa', 'plataforma excelente', 'sistema bom', 'sistema excelente',
        'parabéns', 'congratulações', 'felicitações', 'comemoração',
        'aniversário', 'aniversario', 'celebration', 'celebração',
        'muito obrigado', 'muito obrigada', 'agradeço', 'agradeco',
        'gratidão', 'gratidao', 'reconhecimento', 'reconheço',
        'elogio', 'elogios', 'elogiar', 'elogiei', 'elogiou',
        'feedback positivo', 'feedback bom', 'comentário positivo',
        'comentario positivo', 'opinião positiva', 'opiniao positiva',
        'impressionado', 'impressionada', 'impressionou', 'impressionou-me',
        'superou expectativas', 'superou as expectativas', 'excedeu',
        'surpreendeu', 'surpreendeu-me', 'surpreendeu positivamente',
        'recomendaria', 'recomendarei', 'indicaria', 'indicarei',
        'continuarei', 'continuarei usando', 'continuarei a usar',
        'fidelidade', 'fiel', 'fiel cliente', 'cliente fiel',
        'confiança', 'confianca', 'confio', 'confiamos',
        'parceria', 'parceiro', 'parceira', 'parceiros',
        'equipe nota 10', 'equipe excelente', 'atendimento excelente',
        'serviço excelente', 'servico excelente', 'produto excelente',
        'solução excelente', 'solucao excelente', 'resposta excelente',
        'intuitivo', 'intuitiva', 'fácil de usar', 'facil de usar',
        'user friendly', 'amigável', 'amigavel', 'simples de usar'
    ]
    
    # Frases completas que indicam elogios (maior peso)
    unproductive_phrases = [
        'muito obrigado', 'muito obrigada', 'obrigado pelo atendimento',
        'obrigada pelo atendimento', 'obrigado pela ajuda', 'obrigada pela ajuda',
        'parabéns pela equipe', 'parabéns pelo trabalho', 'parabéns pelo serviço',
        'excelente atendimento', 'atendimento excelente', 'serviço excelente',
        'trabalho excelente', 'equipe excelente', 'produto excelente',
        'muito satisfeito', 'muito satisfeita', 'totalmente satisfeito',
        'totalmente satisfeita', 'completamente satisfeito', 'completamente satisfeita',
        'superou minhas expectativas', 'superou as expectativas',
        'excedeu minhas expectativas', 'excedeu as expectativas',
        'recomendo para', 'recomendo a', 'indicaria para', 'indicaria a',
        'continuarei usando', 'continuarei a usar', 'continuarei sendo cliente',
        'muito grato', 'muito grata', 'grato pelo', 'grata pelo',
        'feliz com o', 'feliz com a', 'satisfeito com o', 'satisfeita com a',
        'adorei o', 'adorei a', 'amei o', 'amei a', 'gostei muito do',
        'gostei muito da', 'muito bom o', 'muito boa a', 'excelente o',
        'excelente a', 'perfeito o', 'perfeita a', 'fantástico o', 'fantástica a',
        'sistema muito intuitivo', 'muito intuitivo', 'sistema intuitivo',
        'interface intuitiva', 'plataforma intuitiva', 'produto intuitivo',
        'fácil de usar', 'facil de usar', 'muito fácil', 'muito facil',
        'user friendly', 'amigável', 'amigavel', 'simples de usar',
        'perfeito sistema', 'sistema perfeito', 'produto perfeito',
        'excelente sistema', 'sistema excelente', 'plataforma excelente',
        'muito bom sistema', 'sistema muito bom', 'produto muito bom',
        'fantástico sistema', 'sistema fantástico', 'produto fantástico',
        'adorei o sistema', 'amei o sistema', 'gostei do sistema',
        'sistema nota 10', 'produto nota 10', 'atendimento nota 10'
    ]
    
    text_lower = text.lower()
    
    # Contar palavras-chave produtivas
    productive_count = sum(1 for keyword in productive_keywords if keyword in text_lower)
    
    # Contar palavras-chave improdutivas
    unproductive_count = sum(1 for keyword in unproductive_keywords if keyword in text_lower)
    
    # Contar frases improdutivas (peso maior)
    unproductive_phrase_count = sum(1 for phrase in unproductive_phrases if phrase in text_lower)
    
    # Lógica de classificação melhorada
    # Se há frases de elogio E nenhuma palavra produtiva, classifica como improdutivo
    if unproductive_phrase_count > 0 and productive_count == 0:
        return "Improdutivo"
    
    # Se há muitas palavras de elogio (3 ou mais) E nenhuma palavra produtiva, classifica como improdutivo
    elif unproductive_count >= 3 and productive_count == 0:
        return "Improdutivo"
    
    # Se há palavras de elogio E nenhuma palavra produtiva, classifica como improdutivo
    elif unproductive_count > 0 and productive_count == 0:
        return "Improdutivo"
    
    # Se há palavras produtivas (prioridade para problemas), classifica como produtivo
    elif productive_count > 0:
        return "Produtivo"
    
    # Se há apenas frases de elogio sem palavras produtivas, classifica como improdutivo
    elif unproductive_phrase_count > 0:
        return "Improdutivo"
    
    # Se há apenas palavras de elogio sem palavras produtivas, classifica como improdutivo
    elif unproductive_count > 0:
        return "Improdutivo"
    
    # Caso contrário, classifica como produtivo (padrão para emails de negócio)
    else:
        return "Produtivo"

def generate_response_with_ai(text, category):
    text_lower = text.lower()
    
    if category == "Produtivo":
        if any(word in text_lower for word in ['login', 'senha', 'acesso', 'autenticação']):
            return generate_login_response(text)
        elif any(word in text_lower for word in ['bug', 'erro', 'problema', 'falha']):
            return generate_bug_response(text)
        elif any(word in text_lower for word in ['suporte', 'ajuda', 'dúvida']):
            return generate_support_response(text)
        elif any(word in text_lower for word in ['pedido', 'status', 'atualização']):
            return generate_status_response(text)
        else:
            return generate_generic_productive_response(text)
    else:
        return generate_improductive_response(text)

def generate_login_response(text):
    return """Obrigado por entrar em contato conosco sobre questões de acesso.

Nossa equipe de suporte técnico foi notificada sobre sua solicitação e está trabalhando para resolver o problema o mais rapidamente possível.

Para agilizar o atendimento, por favor, verifique se:
- Sua senha está correta
- O email de cadastro está correto
- Não há bloqueios temporários na conta

Caso o problema persista, nossa equipe entrará em contato em até 2 horas úteis.

Atenciosamente,
Equipe de Suporte Técnico"""

def generate_bug_response(text):
    return """Obrigado por reportar este problema.

Nossa equipe de desenvolvimento foi notificada sobre o bug reportado e está investigando a causa raiz.

Para nos ajudar a resolver mais rapidamente, seria possível fornecer:
- Passos exatos para reproduzir o problema
- Screenshots ou vídeos do erro
- Informações sobre seu navegador/sistema

Atualizaremos você sobre o progresso em até 24 horas.

Atenciosamente,
Equipe de Desenvolvimento"""

def generate_support_response(text):
    return """Obrigado por entrar em contato conosco.

Recebemos sua solicitação de suporte e nossa equipe especializada está analisando seu caso.

Para garantir um atendimento de qualidade, nossa equipe:
- Analisará sua solicitação em detalhes
- Verificará possíveis soluções
- Entrará em contato com você em até 4 horas úteis

Caso seja urgente, por favor, entre em contato conosco pelo telefone (11) 9999-9999.

Atenciosamente,
Equipe de Suporte ao Cliente"""

def generate_status_response(text):
    return """Obrigado por solicitar informações sobre o status.

Nossa equipe está verificando as informações do seu pedido e preparando um relatório detalhado.

Você receberá em breve:
- Status atual do seu pedido
- Próximos passos previstos
- Prazo estimado para conclusão

Caso precise de informações adicionais, não hesite em nos contatar.

Atenciosamente,
Equipe de Atendimento"""

def generate_generic_productive_response(text):
    return """Obrigado por entrar em contato conosco.

Recebemos sua solicitação e nossa equipe está analisando o caso para fornecer a melhor solução possível.

Nossa equipe especializada:
- Revisará sua solicitação em detalhes
- Consultará os procedimentos internos
- Entrará em contato com você em até 2 horas úteis

Agradecemos sua paciência e confiança em nossos serviços.

Atenciosamente,
Equipe de Atendimento"""

def generate_improductive_response(text):
    return """Muito obrigado pelas suas palavras gentis!

É sempre um prazer receber feedback positivo de nossos clientes. Saber que conseguimos atender suas expectativas nos motiva a continuar oferecendo serviços de excelência.

Sua satisfação é nossa maior recompensa, e esperamos continuar superando suas expectativas no futuro.

Mais uma vez, obrigado pela confiança em nossos serviços.

Atenciosamente,
Equipe AutoU"""

def generate_fallback_response(category):
    if category == "Produtivo":
        return """Obrigado pelo seu email. Recebemos sua solicitação e nossa equipe está analisando o caso. 
        Entraremos em contato em breve com mais informações ou próximos passos. 
        Caso seja urgente, por favor, entre em contato conosco pelo telefone."""
    else:
        return """Obrigado pelo seu email e pelas suas palavras gentis. 
        É sempre um prazer receber feedback positivo de nossos clientes. 
        Esperamos continuar atendendo suas necessidades com excelência."""

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/classify', methods=['POST'])
def classify_email():
    try:
        if 'file' in request.files and request.files['file'].filename:
            file = request.files['file']
            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                file_path = os.path.join(UPLOAD_FOLDER, filename)
                file.save(file_path)
                
                if filename.endswith('.pdf'):
                    text = extract_text_from_pdf(file_path)
                else:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        text = f.read()
                
                os.remove(file_path)
            else:
                return jsonify({'error': 'Tipo de arquivo não suportado'}), 400
        else:
            text = request.form.get('text', '')
            if not text:
                return jsonify({'error': 'Nenhum texto fornecido'}), 400
        
        category = classify_email_with_ai(text)
        response = generate_response_with_ai(text, category)
        
        return jsonify({
            'category': category,
            'response': response,
            'original_text': text[:200] + '...' if len(text) > 200 else text
        })
        
    except Exception as e:
        return jsonify({'error': f'Erro no processamento: {str(e)}'}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(debug=False, host='0.0.0.0', port=port)
