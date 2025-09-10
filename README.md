# Classificador de Emails IA - AutoU

Uma aplicação web inteligente que utiliza machine learning para classificar emails automaticamente e sugerir respostas personalizadas.

## 🚀 Funcionalidades

- **Classificação Automática**: Classifica emails em "Produtivo" ou "Improdutivo"
- **Geração de Respostas**: Sugere respostas personalizadas baseadas no tipo de email
- **Upload de Arquivos**: Suporte para arquivos .txt e .pdf
- **Interface Moderna**: Design responsivo e intuitivo
- **Processamento NLP**: Análise de linguagem natural avançada

## 🛠️ Tecnologias Utilizadas

- **Backend**: Python, Flask, scikit-learn
- **Frontend**: HTML5, CSS3, JavaScript
- **ML**: Naive Bayes, TF-IDF Vectorization
- **NLP**: NLTK para processamento de texto
- **Deploy**: Railway, Gunicorn

## 📦 Instalação

1. Clone o repositório:
```bash
git clone https://github.com/caiopohlmann/teste-autoU.git
cd teste-autoU
```

2. Crie um ambiente virtual:
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate  # Windows
```

3. Instale as dependências:
```bash
pip install -r requirements.txt
```

4. Execute a aplicação:
```bash
python app.py
```

5. Acesse no navegador: `http://localhost:5000`

## 🎯 Como Usar

1. **Upload de Arquivo**: Selecione um arquivo .txt ou .pdf
2. **Texto Direto**: Cole o conteúdo do email na caixa de texto
3. **Classificar**: Clique em "Classificar Email"
4. **Resultado**: Veja a categoria e resposta sugerida
5. **Copiar**: Use o botão para copiar a resposta

## 🧠 Algoritmo de Classificação

O sistema utiliza um modelo de Machine Learning treinado com dados específicos:

- **TF-IDF Vectorization**: Converte texto em vetores numéricos
- **Naive Bayes**: Algoritmo de classificação probabilística
- **Fallback por Palavras-chave**: Sistema de backup para casos incertos

### Categorias

**Produtivo**: Emails que requerem ação imediata
- Solicitações de suporte
- Reportes de bugs
- Dúvidas técnicas
- Solicitações de status

**Improdutivo**: Emails que não necessitam ação
- Agradecimentos
- Felicitações
- Mensagens sociais
- Informações gerais

## 📊 Exemplos de Respostas

### Email Produtivo (Suporte)
```
Obrigado por entrar em contato conosco sobre questões de acesso.

Nossa equipe de suporte técnico foi notificada sobre sua solicitação e está trabalhando para resolver o problema o mais rapidamente possível.

Para agilizar o atendimento, por favor, verifique se:
- Sua senha está correta
- O email de cadastro está correto
- Não há bloqueios temporários na conta

Caso o problema persista, nossa equipe entrará em contato em até 2 horas úteis.

Atenciosamente,
Equipe de Suporte Técnico
```

### Email Improdutivo (Agradecimento)
```
Muito obrigado pelas suas palavras gentis!

É sempre um prazer receber feedback positivo de nossos clientes. Saber que conseguimos atender suas expectativas nos motiva a continuar oferecendo serviços de excelência.

Sua satisfação é nossa maior recompensa, e esperamos continuar superando suas expectativas no futuro.

Mais uma vez, obrigado pela confiança em nossos serviços.

Atenciosamente,
Equipe AutoU
```

## 📈 Melhorias Futuras

- [ ] Integração com APIs de IA (OpenAI, Hugging Face)
- [ ] Treinamento com mais dados
- [ ] Suporte a mais idiomas
- [ ] Dashboard de estatísticas
- [ ] API REST para integração
- [ ] Sistema de feedback para melhorar precisão
---
## 🚀 Deploy

### Railway

A aplicação está hospedada no Railway e pode ser acessada em:

**🌐 [https://classificador-emails.up.railway.app/](https://classificador-emails.up.railway.app/)**

