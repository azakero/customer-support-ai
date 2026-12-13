# Intelligent Customer Support API

> **Status (2026-12-13): Milestones 1–8 complete; testing and evaluation complete.**
> Both RAG endpoints (`POST /tickets/ask` and `POST /tickets/analyze`) have been
> verified end-to-end against PostgreSQL, Pinecone, and a local Ollama instance (`qwen2.5:3b`).
> `POST /tickets/analyze` performs intent, sentiment, and priority prediction plus
> retrieval and generation in a single request.
> The project now has 53 automated tests (89% statement coverage) and a reproducible
> evaluation harness (`scripts/evaluate_models.py`) whose metrics live in `reports/`.
> Docker image + local Compose stack are built and verified (`/health`, `/docs`, classifiers).
> Write endpoints are protected by an optional `X-API-Key` (mandatory when `APP_ENV=production`).
> Remaining: hosted deployment (HF Spaces + Neon), JWT/user roles, and the React frontend
> (Milestones 9–10).
> The roadmap below is kept as the original plan; "Upcoming" sections are historical.

## Current Architecture

customer-suppoprt-ai/
├── alembic.ini
├── app
│   ├── ai
│   │   ├── embeddings
│   │   │   └── __init__.py
│   │   ├── intent
│   │   │   ├── loader.py
│   │   │   ├── predict.py
│   │   │   ├── train.py
│   │   │   ├── utils.py
│   │   │   ├── __init__.py
│   │   ├── preprocess.py
│   │   ├── priority
│   │   │   └── __init__.py
│   │   ├── rag
│   │   │   └── __init__.py
│   │   ├── sentiment
│   │   │   └── __init__.py
│   ├── api
│   │   ├── dependencies.py
│   │   ├── routes
│   │   │   ├── intent.py
│   │   │   ├── tickets.py
│   │   │   ├── __init__.py
│   ├── core
│   │   ├── config.py
│   │   ├── __init__.py
│   ├── database
│   │   ├── base.py
│   │   ├── migrations
│   │   │   ├── env.py
│   │   │   ├── README
│   │   ├── models
│   │   │   ├── ticket.py
│   │   │   ├── __init__.py
│   │   ├── session.py
│   │   ├── __init__.py
│   ├── main.py
│   ├── schemas
│   │   ├── intent.py
│   │   ├── ticket.py
│   │   ├── __init__.py
│   ├── services
│   │   ├── ticket_service.py
│   │   ├── __init__.py
│   ├── __init__.py
├── datasets
│   ├── processed
│   │   └── customer_support_clean.csv
│   └── raw
│       ├── banking77_test.csv
│       ├── banking77_train.csv
│       ├── twitter_full.csv
│       └── twitter_sample.csv
├── main.py
├── models
│   ├── intent_classifier_logistic.joblib
│   ├── intent_classifier_svc.joblib
│   ├── tfidf_vectorizer_logistic.joblib
│   └── tfidf_vectorizer_svc.joblib
├── notebooks
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_banking77_exploration.ipynb
│   └── dummy.ipynb
├── PROJECT_STATUS.md
├── pyproject.toml
├── README.md
├── scripts
│   └── download_banking77.py
├── tests
└── uv.lock


## Datasets

### Customer Support on Twitter
Purpose:
- Text preprocessing
- Embeddings
- Semantic Search
- RAG

### BANKING77
Purpose:
- Intent Detection model

### New datasets for Sentiment and Priority will be decided later

## ✅ Milestone 1: Backend Foundation (Completed)

### Project Setup
- Initialized FastAPI project
- Created project structure
- Configured environment variables
- Added application configuration
- Installed project dependencies

### Database
- Configured PostgreSQL
- Configured SQLAlchemy ORM
- Configured Alembic migrations
- Created initial migration
- Applied migration successfully

## ✅ Milestone 2: Ticket CRUD API (Completed)

### Database Model
- Created Ticket SQLAlchemy model
- Added customer_message column
- Created corresponding Pydantic schemas

### CRUD Endpoints
- POST /tickets
    - Create new support ticket

- GET /tickets
    - Retrieve all tickets

- GET /tickets/{id}
    - Retrieve a single ticket by ID

- PUT /tickets/{id}
    - Update customer_message

- DELETE /tickets/{id}
    - Delete ticket

### Service Layer
- Created reusable get_ticket_or_404() helper
- Refactored GET endpoint to use service function
- Reused service function in PUT endpoint
- Reused service function in DELETE endpoint
- Eliminated duplicate 404 handling logic

### Validation
- Added reusable CustomerMessage type
- Added whitespace stripping
- Added minimum length validation
- Added maximum length validation
- Automatic 422 validation through Pydantic

### Error Handling
- Consistent 404 responses
- Automatic request validation
- Proper HTTP status codes
    - 200 OK
    - 201 Created
    - 204 No Content
    - 404 Not Found
    - 422 Unprocessable Entity

### Testing
- Verified all CRUD endpoints using Swagger
- Verified database updates in PostgreSQL



## ✅ Milestone 3: Data Preparation (Completed)

### Dataset Exploration
- Loaded the Customer Support on Twitter dataset
- Explored dataset structure and columns
- Inspected data types
- Analyzed dataset size
- Identified missing values
- Checked for duplicate records
- Filtered inbound (customer) messages
- Analyzed customer message lengths
- Inspected shortest and longest support messages
- Reviewed random ticket samples

### Exploratory Data Analysis (EDA)
- Calculated word frequencies
- Identified the most common words
- Visualized top word frequencies
- Explored characteristics of customer support messages

### Text Preprocessing
- Created reusable preprocessing module (`app/ai/preprocess.py`)
- Implemented text lowercasing
- Implemented URL removal
- Implemented Twitter mention removal
- Implemented HTML entity removal
- Implemented punctuation removal
- Implemented whitespace normalization
- Built configurable `clean_text()` pipeline

### Tokenization
- Integrated NLTK
- Configured required NLTK resources
- Implemented reusable `tokenize_text()` function
- Compared whitespace tokenization with NLTK tokenization

### Stop Word Processing
- Downloaded and configured NLTK stop words
- Created reusable stop word list
- Implemented `remove_stopwords()` function
- Tested stop word removal on customer messages

### Word Normalization
- Implemented Porter Stemmer
- Implemented WordNet Lemmatizer
- Created reusable `stem_tokens()` function
- Created reusable `lemmatize_tokens()` function
- Compared stemming and lemmatization outputs
- Selected lemmatization for the project

### NLP Pipeline
- Separated text cleaning from token processing
- Created reusable `process_tokens()` pipeline
- Applied preprocessing pipeline to the dataset
- Prepared reusable preprocessing utilities for future AI models

### Project Preparation
- Selected Customer Support on Twitter dataset for:
    - Embeddings
    - Semantic Search
    - Vector Search
    - RAG
- Planned to use the BANKING77 dataset for Intent Detection
- Prepared the project for Milestone 4



## ✅ Milestone 4: Intent Detection (Completed)

Train the first AI model to identify the customer's intent from a support message.

### Phase 1: Dataset Preparation

- Download the BANKING77 dataset
- Explore dataset structure
- Inspect intent labels
- Analyze class distribution
- Apply preprocessing pipeline
- Split into training and testing sets

### Phase 2: Feature Engineering

- Convert text into TF-IDF vectors
- Configure TF-IDF parameters
- Build reusable preprocessing pipeline
- Save vectorizer

### Phase 3: Model Training

- Train Logistic Regression classifier and LinearSVS classifier
- Compare with Naive Bayes (optional)
- Tune hyperparameters
- Evaluate training performance

### Phase 4: Model Evaluation

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix
- Classification Report

### Phase 5: Model Persistence

- Save trained model with Joblib
- Save TF-IDF vectorizer
- Create model loading utilities

### Phase 6: API Integration

- Load model on FastAPI startup
- Create POST /predict-intent endpoint
- Return predicted intent
- Return prediction confidence
- Test endpoint in Swagger

---

# 🚀 Upcoming Milestones

## Milestone 5: Sentiment Analysis

Determine the customer's emotional tone.

### Phase 1: Dataset

- Obtain labeled sentiment dataset
- Explore dataset
- Apply preprocessing

### Phase 2: Model

- Train sentiment classifier
- Evaluate model
- Save trained model

### Phase 3: API Integration

- Create POST /predict-sentiment endpoint
- Return sentiment prediction
- Return confidence score

---

## Milestone 6: Priority Prediction

Automatically estimate ticket urgency.

### Phase 1: Dataset

- Obtain labeled priority dataset
- Prepare data
- Analyze label distribution

### Phase 2: Model

- Train priority classifier
- Evaluate performance
- Save trained model

### Phase 3: API Integration

- Create POST /predict-priority endpoint
- Return predicted priority

---

## Milestone 7: Embeddings & Semantic Search

Retrieve similar customer support tickets.

### Phase 1: Embeddings

- Load Twitter customer support dataset
- Generate embeddings
- Compare embedding models
- Save embeddings

### Phase 2: Vector Database

- Choose vector database
- Store embeddings
- Index vectors

### Phase 3: Semantic Search

- Embed incoming query
- Perform similarity search
- Return most relevant tickets

### Phase 4: API Integration

- Create POST /search endpoint
- Return similar tickets
- Return similarity scores

---

## Milestone 8: RAG (Retrieval-Augmented Generation)

> **Completed.** Retrieval, generation, citations, graceful fallback, and the
> unified `POST /tickets/analyze` endpoint are implemented and tested. The
> endpoint is named `/tickets/analyze` (instead of the originally planned
> `/analyze-ticket`) to stay consistent with the other `/tickets/*` routes.

Generate AI-powered customer support responses.

### Phase 1: Retrieval

- Retrieve similar tickets
- Rank retrieved documents
- Build context

### Phase 2: LLM Integration

- Connect LLM API
- Build prompt template
- Inject retrieved context
- Generate response

### Phase 3: Response Pipeline

- Combine retrieval and generation
- Return citations
- Handle failures gracefully

### Phase 4: AI Endpoint

- Create POST /analyze-ticket endpoint
- Detect intent
- Predict sentiment
- Predict priority
- Retrieve similar tickets
- Generate AI response
- Return unified JSON response

---

## Milestone 9: Authentication & Production Backend

Prepare the backend for production.

### Phase 1: Authentication

- JWT Authentication
- User registration
- User login
- Password hashing
- Protected routes

### Phase 2: Authorization

- User roles
- Permission checks

### Phase 3: Testing

- Unit tests
- Integration tests
- API testing

### Phase 4: Deployment

- Dockerize application
- Configure production settings
- Deploy backend
- Deploy PostgreSQL
- Environment configuration

### Phase 5: Documentation

- Improve README
- API documentation
- Deployment guide

---

## Milestone 10: React Frontend

Build a production-ready interface for the AI Customer Support API.

### Phase 1: Project Setup

- Initialize React application
- Configure routing
- Setup API client
- Environment configuration

### Phase 2: Ticket Management

- Create ticket form
- Ticket list
- Ticket details
- Update ticket
- Delete ticket

### Phase 3: AI Dashboard

- Message input
- Intent prediction
- Sentiment prediction
- Priority prediction
- AI-generated response
- Similar ticket results

### Phase 4: Authentication

- Login page
- Registration page
- Protected routes
- User session management

### Phase 5: UI Improvements

- Loading states
- Error handling
- Responsive design
- Dark mode (optional)

### Phase 6: Frontend Deployment

- Build production bundle
- Deploy frontend
- Connect to deployed backend

---

## 🎯 Final Result

Users can:

- Register and log in
- Create support tickets
- View and manage tickets
- Detect ticket intent
- Analyze customer sentiment
- Predict ticket priority
- Retrieve similar historical tickets
- Receive AI-generated support responses
- Interact through a modern React frontend






















