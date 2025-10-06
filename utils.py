"""
Utility functions for Fraud Detection System
Provides reusable functions for data loading, preprocessing, visualization, and evaluation
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve
)
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# DATA LOADING & PREPROCESSING
# ============================================================================

def load_dataset(filepath):
    """Load fraud detection dataset from CSV"""
    df = pd.read_csv(filepath)
    # Remove trailing comma column if exists
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
    return df

def parse_transaction_time(df, time_column='transactionTime'):
    """Parse transaction time and extract time-based features"""
    df = df.copy()
    df['transactionTime'] = pd.to_datetime(df[time_column], format='%d-%m-%Y %H:%M')

    # Extract time features
    df['transaction_hour'] = df['transactionTime'].dt.hour
    df['transaction_day'] = df['transactionTime'].dt.day
    df['transaction_month'] = df['transactionTime'].dt.month
    df['transaction_dayofweek'] = df['transactionTime'].dt.dayofweek
    df['is_weekend'] = df['transaction_dayofweek'].isin([5, 6]).astype(int)
    df['is_night'] = ((df['transaction_hour'] >= 22) | (df['transaction_hour'] <= 6)).astype(int)

    return df

def extract_geo_features(df, geo_column='geoLocation'):
    """Extract country and city from geoLocation"""
    df = df.copy()
    df['country'] = df[geo_column].str.split('-').str[0]
    df['city'] = df[geo_column].str.split('-').str[1]
    return df

def get_missing_value_summary(df):
    """Generate missing value summary"""
    missing = pd.DataFrame({
        'Column': df.columns,
        'Missing_Count': df.isnull().sum().values,
        'Missing_Percentage': (df.isnull().sum().values / len(df) * 100).round(2)
    })
    return missing[missing['Missing_Count'] > 0].sort_values('Missing_Count', ascending=False)

def get_data_summary(df):
    """Generate comprehensive data summary"""
    summary = {
        'Total Rows': len(df),
        'Total Columns': len(df.columns),
        'Memory Usage': f"{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB",
        'Duplicate Rows': df.duplicated().sum(),
        'Numerical Features': df.select_dtypes(include=[np.number]).shape[1],
        'Categorical Features': df.select_dtypes(include=['object']).shape[1]
    }
    return pd.DataFrame([summary]).T.rename(columns={0: 'Value'})

# ============================================================================
# EXPLORATORY DATA ANALYSIS
# ============================================================================

def plot_target_distribution(df, target_column='isFraud', figsize=(10, 5)):
    """Plot target variable distribution"""
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Count plot
    value_counts = df[target_column].value_counts()
    axes[0].bar(['Genuine (0)', 'Fraud (1)'], value_counts.values, color=['#2ecc71', '#e74c3c'])
    axes[0].set_title('Fraud Distribution (Count)', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Count')
    for i, v in enumerate(value_counts.values):
        axes[0].text(i, v + 50, str(v), ha='center', fontweight='bold')

    # Percentage plot
    percentages = (value_counts / len(df) * 100).values
    axes[1].pie(percentages, labels=['Genuine (0)', 'Fraud (1)'], autopct='%1.2f%%',
                colors=['#2ecc71', '#e74c3c'], startangle=90)
    axes[1].set_title('Fraud Distribution (Percentage)', fontsize=14, fontweight='bold')

    plt.tight_layout()
    return fig

def plot_numerical_distributions(df, numerical_cols, target='isFraud', figsize=(15, 10)):
    """Plot distributions of numerical features by fraud status"""
    n_cols = 3
    n_rows = (len(numerical_cols) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = axes.flatten()

    for idx, col in enumerate(numerical_cols):
        if col in df.columns:
            df[df[target] == 0][col].hist(ax=axes[idx], alpha=0.6, label='Genuine',
                                          bins=30, color='#2ecc71', edgecolor='black')
            df[df[target] == 1][col].hist(ax=axes[idx], alpha=0.6, label='Fraud',
                                          bins=30, color='#e74c3c', edgecolor='black')
            axes[idx].set_title(f'{col}', fontsize=10, fontweight='bold')
            axes[idx].legend()
            axes[idx].set_xlabel('')

    # Hide empty subplots
    for idx in range(len(numerical_cols), len(axes)):
        axes[idx].axis('off')

    plt.tight_layout()
    return fig

def plot_categorical_distributions(df, categorical_cols, target='isFraud', figsize=(15, 10)):
    """Plot fraud rates by categorical features"""
    n_cols = 2
    n_rows = (len(categorical_cols) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = axes.flatten()

    for idx, col in enumerate(categorical_cols):
        if col in df.columns:
            fraud_rates = df.groupby(col)[target].agg(['sum', 'count'])
            fraud_rates['rate'] = (fraud_rates['sum'] / fraud_rates['count'] * 100).round(2)
            fraud_rates = fraud_rates.sort_values('rate', ascending=False)

            axes[idx].barh(fraud_rates.index.astype(str), fraud_rates['rate'], color='#3498db')
            axes[idx].set_title(f'Fraud Rate by {col}', fontsize=10, fontweight='bold')
            axes[idx].set_xlabel('Fraud Rate (%)')

            # Add percentage labels
            for i, v in enumerate(fraud_rates['rate'].values):
                axes[idx].text(v + 0.5, i, f'{v:.1f}%', va='center', fontsize=8)

    # Hide empty subplots
    for idx in range(len(categorical_cols), len(axes)):
        axes[idx].axis('off')

    plt.tight_layout()
    return fig

def plot_correlation_heatmap(df, numerical_cols, figsize=(12, 10)):
    """Plot correlation heatmap for numerical features"""
    corr_data = df[numerical_cols].corr()

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(corr_data, annot=True, fmt='.2f', cmap='coolwarm',
                center=0, square=True, ax=ax, cbar_kws={'shrink': 0.8})
    ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    return fig

def detect_outliers_iqr(df, column):
    """Detect outliers using IQR method"""
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)]
    return len(outliers), (len(outliers) / len(df) * 100)

def get_outlier_summary(df, numerical_cols):
    """Generate outlier summary for numerical columns"""
    outlier_data = []
    for col in numerical_cols:
        if col in df.columns:
            count, pct = detect_outliers_iqr(df, col)
            outlier_data.append({
                'Feature': col,
                'Outlier_Count': count,
                'Outlier_Percentage': round(pct, 2)
            })
    return pd.DataFrame(outlier_data)

# ============================================================================
# PREPROCESSING & FEATURE ENGINEERING
# ============================================================================

def preprocess_features(df, target_column='isFraud', test_size=0.2, random_state=42):
    """
    Comprehensive preprocessing pipeline
    Returns: X_train, X_test, y_train, y_test, feature_names, encoders
    """
    df = df.copy()

    # Parse time features
    df = parse_transaction_time(df)
    df = extract_geo_features(df)

    # Drop non-predictive columns
    cols_to_drop = ['transactionID', 'customerID', 'transactionTime',
                    'geoLocation', 'ipAddress', 'browserFingerprint', 'city']
    df = df.drop(columns=[col for col in cols_to_drop if col in df.columns])

    # Separate target
    y = df[target_column]
    X = df.drop(columns=[target_column])

    # Identify categorical and numerical columns
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()

    # Encode categorical variables
    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        label_encoders[col] = le

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Scale numerical features
    scaler = StandardScaler()
    X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
    X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])

    encoders = {
        'label_encoders': label_encoders,
        'scaler': scaler,
        'categorical_cols': categorical_cols,
        'numerical_cols': numerical_cols
    }

    return X_train, X_test, y_train, y_test, X.columns.tolist(), encoders

# ============================================================================
# MODEL EVALUATION
# ============================================================================

def evaluate_model(y_true, y_pred, y_pred_proba=None, model_name='Model'):
    """Comprehensive model evaluation"""
    metrics = {
        'Model': model_name,
        'Accuracy': round(accuracy_score(y_true, y_pred), 4),
        'Precision': round(precision_score(y_true, y_pred, zero_division=0), 4),
        'Recall': round(recall_score(y_true, y_pred, zero_division=0), 4),
        'F1-Score': round(f1_score(y_true, y_pred, zero_division=0), 4)
    }

    if y_pred_proba is not None:
        metrics['AUC-ROC'] = round(roc_auc_score(y_true, y_pred_proba), 4)

    return metrics

def plot_confusion_matrix(y_true, y_pred, model_name='Model', figsize=(8, 6)):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Genuine', 'Fraud'],
                yticklabels=['Genuine', 'Fraud'])
    ax.set_title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
    ax.set_ylabel('Actual', fontsize=12)
    ax.set_xlabel('Predicted', fontsize=12)
    plt.tight_layout()
    return fig

def plot_roc_curve(y_true, y_pred_proba, model_name='Model', figsize=(8, 6)):
    """Plot ROC curve"""
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    auc = roc_auc_score(y_true, y_pred_proba)

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(fpr, tpr, label=f'{model_name} (AUC = {auc:.4f})', linewidth=2)
    ax.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title(f'ROC Curve - {model_name}', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    return fig

def plot_precision_recall_curve_custom(y_true, y_pred_proba, model_name='Model', figsize=(8, 6)):
    """Plot Precision-Recall curve"""
    precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(recall, precision, label=f'{model_name}', linewidth=2)
    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title(f'Precision-Recall Curve - {model_name}', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    return fig

def compare_models(results_list):
    """Compare multiple models and return metrics dataframe"""
    df_results = pd.DataFrame(results_list)
    df_results = df_results.sort_values('AUC-ROC', ascending=False) if 'AUC-ROC' in df_results.columns else df_results
    return df_results

def plot_model_comparison(results_df, figsize=(12, 6)):
    """Plot model comparison"""
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']
    metrics = [m for m in metrics if m in results_df.columns]

    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(len(results_df))
    width = 0.15

    for i, metric in enumerate(metrics):
        ax.bar(x + i * width, results_df[metric], width, label=metric)

    ax.set_xlabel('Models', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(results_df['Model'], rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    return fig

# ============================================================================
# REPORTING
# ============================================================================

def save_figure(fig, filename, dpi=100):
    """Save matplotlib figure"""
    fig.savefig(filename, dpi=dpi, bbox_inches='tight')
    print(f"Figure saved: {filename}")

def generate_classification_report_df(y_true, y_pred):
    """Generate classification report as DataFrame"""
    report = classification_report(y_true, y_pred, target_names=['Genuine', 'Fraud'], output_dict=True)
    df_report = pd.DataFrame(report).transpose()
    return df_report.round(4)

# ============================================================================
# BASELINE MODELS
# ============================================================================

def train_logistic_regression(X_train, y_train, random_state=42, max_iter=1000):
    """Train Logistic Regression model"""
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression(random_state=random_state, max_iter=max_iter, n_jobs=-1)
    model.fit(X_train, y_train)
    return model

def train_random_forest(X_train, y_train, n_estimators=100, random_state=42):
    """Train Random Forest model"""
    from sklearn.ensemble import RandomForestClassifier

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
        max_depth=10
    )
    model.fit(X_train, y_train)
    return model

def predict_and_evaluate(model, X_test, y_test, model_name='Model'):
    """Make predictions and evaluate model performance"""
    import time

    # Measure prediction time
    start_time = time.time()
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    prediction_time = (time.time() - start_time) * 1000  # Convert to ms

    # Calculate metrics
    metrics = evaluate_model(y_test, y_pred, y_pred_proba, model_name)
    metrics['Avg_Prediction_Time_ms'] = round(prediction_time / len(X_test), 2)

    return y_pred, y_pred_proba, metrics

def get_feature_importance(model, feature_names, top_n=10):
    """Extract feature importance from tree-based models"""
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:top_n]

        importance_df = pd.DataFrame({
            'Feature': [feature_names[i] for i in indices],
            'Importance': importances[indices]
        }).round(4)

        return importance_df
    elif hasattr(model, 'coef_'):
        # For logistic regression
        coef = model.coef_[0]
        indices = np.argsort(np.abs(coef))[::-1][:top_n]

        importance_df = pd.DataFrame({
            'Feature': [feature_names[i] for i in indices],
            'Coefficient': coef[indices]
        }).round(4)

        return importance_df
    else:
        return None

def plot_feature_importance(importance_df, model_name='Model', figsize=(10, 6)):
    """Plot feature importance"""
    fig, ax = plt.subplots(figsize=figsize)

    if 'Importance' in importance_df.columns:
        ax.barh(importance_df['Feature'], importance_df['Importance'], color='#3498db')
        ax.set_xlabel('Importance', fontsize=12)
    else:
        colors = ['#e74c3c' if x < 0 else '#2ecc71' for x in importance_df['Coefficient']]
        ax.barh(importance_df['Feature'], importance_df['Coefficient'], color=colors)
        ax.set_xlabel('Coefficient', fontsize=12)

    ax.set_title(f'Feature Importance - {model_name}', fontsize=14, fontweight='bold')
    ax.set_ylabel('Features', fontsize=12)
    ax.invert_yaxis()
    plt.tight_layout()
    return fig

def save_model(model, filepath):
    """Save trained model to disk"""
    import pickle
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)
    print(f"✓ Model saved: {filepath}")

def load_model(filepath):
    """Load trained model from disk"""
    import pickle
    with open(filepath, 'rb') as f:
        model = pickle.load(f)
    return model

# ============================================================================
# ADVANCED MODELS & CLASS IMBALANCE
# ============================================================================

def train_xgboost(X_train, y_train, scale_pos_weight=None, random_state=42):
    """Train XGBoost model with optional class weighting"""
    import xgboost as xgb

    params = {
        'max_depth': 6,
        'learning_rate': 0.1,
        'n_estimators': 100,
        'objective': 'binary:logistic',
        'random_state': random_state,
        'n_jobs': -1,
        'eval_metric': 'auc'
    }

    if scale_pos_weight is not None:
        params['scale_pos_weight'] = scale_pos_weight

    model = xgb.XGBClassifier(**params)
    model.fit(X_train, y_train)
    return model

def apply_smote(X_train, y_train, sampling_strategy='auto', random_state=42):
    """Apply SMOTE oversampling to balance classes"""
    from imblearn.over_sampling import SMOTE

    smote = SMOTE(sampling_strategy=sampling_strategy, random_state=random_state)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

    print(f"Original class distribution: {np.bincount(y_train)}")
    print(f"After SMOTE: {np.bincount(y_resampled)}")

    return X_resampled, y_resampled

def apply_random_undersampling(X_train, y_train, sampling_strategy='auto', random_state=42):
    """Apply random undersampling to balance classes"""
    from imblearn.under_sampling import RandomUnderSampler

    rus = RandomUnderSampler(sampling_strategy=sampling_strategy, random_state=random_state)
    X_resampled, y_resampled = rus.fit_resample(X_train, y_train)

    print(f"Original class distribution: {np.bincount(y_train)}")
    print(f"After undersampling: {np.bincount(y_resampled)}")

    return X_resampled, y_resampled

def apply_smote_tomek(X_train, y_train, random_state=42):
    """Apply SMOTE + Tomek Links (combined over/under sampling)"""
    from imblearn.combine import SMOTETomek

    smt = SMOTETomek(random_state=random_state)
    X_resampled, y_resampled = smt.fit_resample(X_train, y_train)

    print(f"Original class distribution: {np.bincount(y_train)}")
    print(f"After SMOTE-Tomek: {np.bincount(y_resampled)}")

    return X_resampled, y_resampled

def build_autoencoder(input_dim, encoding_dim=10):
    """Build autoencoder model for anomaly detection"""
    try:
        from tensorflow import keras
        from tensorflow.keras import layers

        # Encoder
        encoder_input = layers.Input(shape=(input_dim,))
        encoded = layers.Dense(encoding_dim * 2, activation='relu')(encoder_input)
        encoded = layers.Dense(encoding_dim, activation='relu')(encoded)

        # Decoder
        decoded = layers.Dense(encoding_dim * 2, activation='relu')(encoded)
        decoded = layers.Dense(input_dim, activation='sigmoid')(decoded)

        # Autoencoder model
        autoencoder = keras.Model(encoder_input, decoded)
        autoencoder.compile(optimizer='adam', loss='mse')

        return autoencoder
    except ImportError:
        print("⚠️  TensorFlow not available, skipping autoencoder")
        return None

def train_autoencoder(autoencoder, X_train, epochs=50, batch_size=32, validation_split=0.1, verbose=0):
    """Train autoencoder on normal (genuine) transactions only"""
    if autoencoder is None:
        return None

    history = autoencoder.fit(
        X_train, X_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        verbose=verbose
    )
    return history

def predict_autoencoder_anomalies(autoencoder, X_test, threshold_percentile=95):
    """Predict anomalies using reconstruction error"""
    if autoencoder is None:
        return None, None

    # Get reconstruction error
    reconstructions = autoencoder.predict(X_test, verbose=0)
    mse = np.mean(np.power(X_test - reconstructions, 2), axis=1)

    # Set threshold at percentile of errors
    threshold = np.percentile(mse, threshold_percentile)

    # Predict: high reconstruction error = anomaly (fraud)
    y_pred = (mse > threshold).astype(int)
    y_pred_proba = (mse - mse.min()) / (mse.max() - mse.min())  # Normalize to [0,1]

    return y_pred, y_pred_proba

def plot_imbalance_comparison(original_dist, resampled_dist, method_name, figsize=(10, 5)):
    """Plot class distribution before and after resampling"""
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Original
    axes[0].bar(['Genuine (0)', 'Fraud (1)'], original_dist, color=['#2ecc71', '#e74c3c'])
    axes[0].set_title('Original Distribution', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Count')
    for i, v in enumerate(original_dist):
        axes[0].text(i, v + 50, str(v), ha='center', fontweight='bold')

    # Resampled
    axes[1].bar(['Genuine (0)', 'Fraud (1)'], resampled_dist, color=['#2ecc71', '#e74c3c'])
    axes[1].set_title(f'After {method_name}', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Count')
    for i, v in enumerate(resampled_dist):
        axes[1].text(i, v + 50, str(v), ha='center', fontweight='bold')

    plt.tight_layout()
    return fig

# ============================================================================
# HYPERPARAMETER TUNING
# ============================================================================

def tune_random_forest_grid(X_train, y_train, param_grid=None, cv=3, scoring='roc_auc', random_state=42):
    """Grid search for Random Forest hyperparameter tuning"""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GridSearchCV

    if param_grid is None:
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 15, 20],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }

    rf = RandomForestClassifier(random_state=random_state, n_jobs=-1)
    grid_search = GridSearchCV(rf, param_grid, cv=cv, scoring=scoring, n_jobs=-1, verbose=1)
    grid_search.fit(X_train, y_train)

    return grid_search.best_estimator_, grid_search.best_params_, grid_search.best_score_

def tune_xgboost_random(X_train, y_train, param_distributions=None, n_iter=20, cv=3, scoring='roc_auc', random_state=42):
    """Random search for XGBoost hyperparameter tuning"""
    import xgboost as xgb
    from sklearn.model_selection import RandomizedSearchCV

    if param_distributions is None:
        param_distributions = {
            'max_depth': [6, 8, 10, 12],
            'learning_rate': [0.01, 0.05, 0.1, 0.2],
            'n_estimators': [100, 200, 300, 500],
            'subsample': [0.8, 0.9, 1.0],
            'colsample_bytree': [0.8, 0.9, 1.0]
        }

    xgb_model = xgb.XGBClassifier(random_state=random_state, n_jobs=-1, eval_metric='auc')
    random_search = RandomizedSearchCV(
        xgb_model, param_distributions, n_iter=n_iter, cv=cv,
        scoring=scoring, n_jobs=-1, verbose=1, random_state=random_state
    )
    random_search.fit(X_train, y_train)

    return random_search.best_estimator_, random_search.best_params_, random_search.best_score_

def tune_xgboost_bayesian(X_train, y_train, n_trials=30, cv=3, random_state=42):
    """Bayesian optimization for XGBoost using Optuna"""
    try:
        import optuna
        import xgboost as xgb
        from sklearn.model_selection import cross_val_score

        def objective(trial):
            params = {
                'max_depth': trial.suggest_int('max_depth', 6, 12),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
                'n_estimators': trial.suggest_int('n_estimators', 100, 500),
                'subsample': trial.suggest_float('subsample', 0.7, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.7, 1.0),
                'min_child_weight': trial.suggest_int('min_child_weight', 1, 7),
                'gamma': trial.suggest_float('gamma', 0, 0.5),
                'random_state': random_state,
                'n_jobs': -1,
                'eval_metric': 'auc'
            }

            model = xgb.XGBClassifier(**params)
            score = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc', n_jobs=-1).mean()
            return score

        study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=random_state))
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

        best_params = study.best_params
        best_score = study.best_value

        # Train final model with best params
        best_model = xgb.XGBClassifier(**best_params)
        best_model.fit(X_train, y_train)

        return best_model, best_params, best_score, study
    except ImportError:
        print("⚠️  Optuna not available, falling back to RandomizedSearchCV")
        return tune_xgboost_random(X_train, y_train, n_iter=n_trials, cv=cv, random_state=random_state) + (None,)

# ============================================================================
# ERROR ANALYSIS
# ============================================================================

def get_error_analysis(X_test, y_test, y_pred, feature_names):
    """Analyze false positives and false negatives"""
    # Create analysis dataframe
    X_test_df = pd.DataFrame(X_test, columns=feature_names) if isinstance(X_test, np.ndarray) else X_test.copy()
    X_test_df['actual'] = y_test.values if hasattr(y_test, 'values') else y_test
    X_test_df['predicted'] = y_pred

    # Classify errors
    X_test_df['error_type'] = 'Correct'
    X_test_df.loc[(X_test_df['actual'] == 0) & (X_test_df['predicted'] == 1), 'error_type'] = 'False Positive'
    X_test_df.loc[(X_test_df['actual'] == 1) & (X_test_df['predicted'] == 0), 'error_type'] = 'False Negative'

    # Error summary
    error_summary = X_test_df['error_type'].value_counts()

    # False positives and false negatives
    fp_df = X_test_df[X_test_df['error_type'] == 'False Positive']
    fn_df = X_test_df[X_test_df['error_type'] == 'False Negative']

    return X_test_df, error_summary, fp_df, fn_df

def plot_error_distribution(error_summary, figsize=(10, 6)):
    """Plot error type distribution"""
    fig, ax = plt.subplots(figsize=figsize)

    colors = {'Correct': '#2ecc71', 'False Positive': '#e74c3c', 'False Negative': '#f39c12'}
    color_list = [colors.get(x, '#95a5a6') for x in error_summary.index]

    ax.bar(error_summary.index, error_summary.values, color=color_list)
    ax.set_title('Error Type Distribution', fontsize=14, fontweight='bold')
    ax.set_ylabel('Count', fontsize=12)
    ax.set_xlabel('Prediction Category', fontsize=12)

    # Add value labels
    for i, v in enumerate(error_summary.values):
        ax.text(i, v + 10, str(v), ha='center', fontweight='bold')

    plt.tight_layout()
    return fig

def analyze_error_features(fp_df, fn_df, correct_df, feature_cols, top_n=5):
    """Compare feature distributions between errors and correct predictions"""
    results = []

    for col in feature_cols:
        if col not in ['actual', 'predicted', 'error_type']:
            fp_mean = fp_df[col].mean() if len(fp_df) > 0 else 0
            fn_mean = fn_df[col].mean() if len(fn_df) > 0 else 0
            correct_mean = correct_df[col].mean() if len(correct_df) > 0 else 0

            results.append({
                'Feature': col,
                'FP_Mean': round(fp_mean, 4),
                'FN_Mean': round(fn_mean, 4),
                'Correct_Mean': round(correct_mean, 4),
                'FP_Diff': round(fp_mean - correct_mean, 4),
                'FN_Diff': round(fn_mean - correct_mean, 4)
            })

    df_analysis = pd.DataFrame(results)

    # Sort by absolute difference from correct predictions
    df_analysis['Max_Diff'] = df_analysis[['FP_Diff', 'FN_Diff']].abs().max(axis=1)
    df_analysis = df_analysis.sort_values('Max_Diff', ascending=False).head(top_n)

    return df_analysis.drop('Max_Diff', axis=1)

def plot_error_feature_comparison(error_feature_df, figsize=(12, 6)):
    """Plot feature comparison between error types"""
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # False Positives
    top_fp = error_feature_df.nlargest(5, 'FP_Diff')
    axes[0].barh(top_fp['Feature'], top_fp['FP_Diff'], color='#e74c3c')
    axes[0].set_title('Features Contributing to False Positives', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Mean Difference from Correct Predictions')
    axes[0].axvline(0, color='black', linestyle='--', linewidth=0.8)

    # False Negatives
    top_fn = error_feature_df.nlargest(5, 'FN_Diff')
    axes[1].barh(top_fn['Feature'], top_fn['FN_Diff'], color='#f39c12')
    axes[1].set_title('Features Contributing to False Negatives', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Mean Difference from Correct Predictions')
    axes[1].axvline(0, color='black', linestyle='--', linewidth=0.8)

    plt.tight_layout()
    return fig

def plot_precision_recall_vs_threshold(y_true, y_pred_proba, figsize=(10, 6)):
    """Plot precision, recall, and F1-score vs classification threshold"""
    thresholds = np.arange(0.1, 0.91, 0.05)
    precisions = []
    recalls = []
    f1_scores = []

    for threshold in thresholds:
        y_pred_thresh = (y_pred_proba >= threshold).astype(int)
        precisions.append(precision_score(y_true, y_pred_thresh, zero_division=0))
        recalls.append(recall_score(y_true, y_pred_thresh, zero_division=0))
        f1_scores.append(f1_score(y_true, y_pred_thresh, zero_division=0))

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(thresholds, precisions, label='Precision', marker='o', linewidth=2)
    ax.plot(thresholds, recalls, label='Recall', marker='s', linewidth=2)
    ax.plot(thresholds, f1_scores, label='F1-Score', marker='^', linewidth=2)
    ax.axvline(0.5, color='red', linestyle='--', linewidth=1, label='Default Threshold (0.5)')

    ax.set_xlabel('Classification Threshold', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Precision-Recall Trade-off vs Threshold', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    return fig

def find_optimal_threshold(y_true, y_pred_proba, metric='f1'):
    """Find optimal threshold based on specified metric"""
    thresholds = np.arange(0.1, 0.91, 0.01)
    best_threshold = 0.5
    best_score = 0

    for threshold in thresholds:
        y_pred_thresh = (y_pred_proba >= threshold).astype(int)

        if metric == 'f1':
            score = f1_score(y_true, y_pred_thresh, zero_division=0)
        elif metric == 'precision':
            score = precision_score(y_true, y_pred_thresh, zero_division=0)
        elif metric == 'recall':
            score = recall_score(y_true, y_pred_thresh, zero_division=0)
        else:
            score = f1_score(y_true, y_pred_thresh, zero_division=0)

        if score > best_score:
            best_score = score
            best_threshold = threshold

    return best_threshold, best_score

def generate_tuning_report(baseline_metrics, tuned_metrics, best_params, cv_score):
    """Generate hyperparameter tuning report"""
    report = {
        'Baseline Performance': baseline_metrics,
        'Tuned Performance': tuned_metrics,
        'Best Parameters': best_params,
        'CV Score': round(cv_score, 4),
        'AUC Improvement': round(tuned_metrics.get('AUC-ROC', 0) - baseline_metrics.get('AUC-ROC', 0), 4),
        'F1 Improvement': round(tuned_metrics.get('F1-Score', 0) - baseline_metrics.get('F1-Score', 0), 4)
    }
    return report

# ============================================================================
# DEPLOYMENT & API
# ============================================================================

def create_prediction_payload(transaction_data):
    """Create API prediction payload from transaction data"""
    return {
        'transactionAmount': float(transaction_data.get('transactionAmount', 0)),
        'merchantCategory': str(transaction_data.get('merchantCategory', 'Others')),
        'deviceType': str(transaction_data.get('deviceType', 'Web')),
        'paymentMethod': str(transaction_data.get('paymentMethod', 'CreditCard')),
        'transactionVelocity': int(transaction_data.get('transactionVelocity', 0)),
        'isInternational': int(transaction_data.get('isInternational', 0)),
        'previousChargebackHistory': int(transaction_data.get('previousChargebackHistory', 0)),
        'country': str(transaction_data.get('country', 'USA')),
        'transaction_hour': int(transaction_data.get('transaction_hour', 12)),
        'transaction_day': int(transaction_data.get('transaction_day', 1)),
        'transaction_month': int(transaction_data.get('transaction_month', 1)),
        'transaction_dayofweek': int(transaction_data.get('transaction_dayofweek', 0)),
        'is_weekend': int(transaction_data.get('is_weekend', 0)),
        'is_night': int(transaction_data.get('is_night', 0))
    }

def generate_synthetic_transaction(fraud_probability=0.1, random_state=None):
    """Generate a synthetic transaction for testing"""
    if random_state is not None:
        np.random.seed(random_state)

    is_fraud = np.random.random() < fraud_probability

    # Base transaction
    transaction = {
        'transactionAmount': np.random.lognormal(4, 1.5) if not is_fraud else np.random.lognormal(5, 2),
        'merchantCategory': np.random.choice(['Retail', 'Food', 'Travel', 'Others'], p=[0.4, 0.3, 0.2, 0.1]),
        'deviceType': np.random.choice(['Web', 'Mobile', 'POS'], p=[0.4, 0.4, 0.2]),
        'paymentMethod': np.random.choice(['CreditCard', 'NetBanking', 'Wallet'], p=[0.5, 0.3, 0.2]),
        'transactionVelocity': np.random.poisson(5) if not is_fraud else np.random.poisson(10),
        'isInternational': 1 if np.random.random() < (0.3 if is_fraud else 0.1) else 0,
        'previousChargebackHistory': np.random.poisson(1) if not is_fraud else np.random.poisson(3),
        'country': np.random.choice(['USA', 'UK', 'India', 'China', 'Brazil']),
        'transaction_hour': np.random.randint(0, 24),
        'transaction_day': np.random.randint(1, 29),
        'transaction_month': np.random.randint(1, 13),
        'transaction_dayofweek': np.random.randint(0, 7),
        'is_weekend': np.random.randint(0, 2),
        'is_night': np.random.randint(0, 2),
        'actual_fraud': int(is_fraud)
    }

    return transaction

def simulate_transaction_stream(n_transactions=1000, fraud_rate=0.1, random_state=42):
    """Simulate a stream of transactions"""
    transactions = []
    for i in range(n_transactions):
        txn = generate_synthetic_transaction(fraud_rate, random_state=random_state+i if random_state else None)
        txn['transaction_id'] = f'TXN_{i:06d}'
        transactions.append(txn)
    return transactions

def benchmark_latency(model, X_test, n_runs=100):
    """Benchmark model prediction latency"""
    import time

    latencies = []
    for _ in range(n_runs):
        # Single prediction (most realistic for API)
        sample_idx = np.random.randint(0, len(X_test))
        sample = X_test[sample_idx:sample_idx+1]

        start = time.time()
        _ = model.predict(sample)
        _ = model.predict_proba(sample)
        end = time.time()

        latencies.append((end - start) * 1000)  # Convert to ms

    return {
        'mean_ms': round(np.mean(latencies), 4),
        'median_ms': round(np.median(latencies), 4),
        'p95_ms': round(np.percentile(latencies, 95), 4),
        'p99_ms': round(np.percentile(latencies, 99), 4),
        'min_ms': round(np.min(latencies), 4),
        'max_ms': round(np.max(latencies), 4),
        'std_ms': round(np.std(latencies), 4)
    }

def plot_latency_distribution(latency_results, model_name='Model', figsize=(10, 6)):
    """Plot latency distribution"""
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Box plot
    metrics = ['mean_ms', 'median_ms', 'p95_ms', 'p99_ms']
    values = [latency_results[m] for m in metrics]
    axes[0].bar(range(len(metrics)), values, color='#3498db')
    axes[0].set_xticks(range(len(metrics)))
    axes[0].set_xticklabels(['Mean', 'Median', 'P95', 'P99'], rotation=0)
    axes[0].set_ylabel('Latency (ms)', fontsize=12)
    axes[0].set_title(f'{model_name} - Latency Metrics', fontsize=12, fontweight='bold')
    axes[0].axhline(200, color='red', linestyle='--', linewidth=1, label='SLA (200ms)')
    axes[0].legend()
    axes[0].grid(axis='y', alpha=0.3)

    # Add value labels
    for i, v in enumerate(values):
        axes[0].text(i, v + 0.5, f'{v:.2f}', ha='center', fontweight='bold')

    # SLA compliance
    sla_compliant = latency_results['p99_ms'] < 200
    compliance_pct = 100 if sla_compliant else (200 / latency_results['p99_ms']) * 100

    axes[1].text(0.5, 0.6, f'SLA Compliance', ha='center', fontsize=16, fontweight='bold')
    axes[1].text(0.5, 0.4, f'{compliance_pct:.1f}%', ha='center', fontsize=48,
                 color='#2ecc71' if sla_compliant else '#e74c3c', fontweight='bold')
    axes[1].text(0.5, 0.2, f'P99: {latency_results["p99_ms"]:.2f} ms\nSLA: < 200 ms',
                 ha='center', fontsize=12)
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1)
    axes[1].axis('off')

    plt.tight_layout()
    return fig

def calculate_throughput(latency_ms, concurrency=1):
    """Calculate theoretical throughput (transactions per second)"""
    if latency_ms <= 0:
        return float('inf')
    # Throughput = Concurrency / Latency
    throughput = (concurrency / latency_ms) * 1000  # Convert to seconds
    return round(throughput, 2)

def plot_throughput_analysis(latency_results, target_tps=10000, figsize=(10, 6)):
    """Plot throughput vs concurrency analysis"""
    mean_latency = latency_results['mean_ms']
    p95_latency = latency_results['p95_ms']

    concurrency_levels = [1, 10, 50, 100, 200, 500, 1000]
    throughput_mean = [calculate_throughput(mean_latency, c) for c in concurrency_levels]
    throughput_p95 = [calculate_throughput(p95_latency, c) for c in concurrency_levels]

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(concurrency_levels, throughput_mean, marker='o', linewidth=2, label='Mean Latency')
    ax.plot(concurrency_levels, throughput_p95, marker='s', linewidth=2, label='P95 Latency')
    ax.axhline(target_tps, color='red', linestyle='--', linewidth=1, label=f'Target ({target_tps} TPS)')

    ax.set_xlabel('Concurrency Level', fontsize=12)
    ax.set_ylabel('Throughput (TPS)', fontsize=12)
    ax.set_title('Throughput vs Concurrency', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_xscale('log')
    ax.set_yscale('log')

    # Find required concurrency for target TPS
    required_concurrency_mean = target_tps * mean_latency / 1000
    required_concurrency_p95 = target_tps * p95_latency / 1000

    ax.text(0.5, 0.05, f'Required concurrency for {target_tps} TPS:\n'
                       f'Mean: {required_concurrency_mean:.0f} | P95: {required_concurrency_p95:.0f}',
            transform=ax.transAxes, ha='center', fontsize=10,
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    return fig

# ============================================================================
# MONITORING & DRIFT DETECTION
# ============================================================================

def detect_feature_drift(reference_data, current_data, feature_name, threshold=0.05):
    """
    Detect distribution drift using Kolmogorov-Smirnov test
    Returns: (drift_detected, p_value, ks_statistic)
    """
    from scipy import stats

    ref_values = reference_data[feature_name].dropna()
    curr_values = current_data[feature_name].dropna()

    # KS test
    ks_stat, p_value = stats.ks_2samp(ref_values, curr_values)

    drift_detected = p_value < threshold

    return drift_detected, p_value, ks_stat

def analyze_all_features_drift(reference_df, current_df, features, threshold=0.05):
    """Analyze drift across all features"""
    drift_results = []

    for feature in features:
        if feature in reference_df.columns and feature in current_df.columns:
            drift, p_val, ks_stat = detect_feature_drift(
                reference_df, current_df, feature, threshold
            )

            drift_results.append({
                'Feature': feature,
                'Drift_Detected': drift,
                'P_Value': round(p_val, 6),
                'KS_Statistic': round(ks_stat, 4),
                'Status': '⚠️ DRIFT' if drift else '✅ OK'
            })

    return pd.DataFrame(drift_results)

def plot_drift_analysis(drift_df, figsize=(12, 6)):
    """Plot feature drift analysis"""
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Drift detection bar chart
    drift_counts = drift_df['Status'].value_counts()
    colors = ['#2ecc71' if '✅' in x else '#e74c3c' for x in drift_counts.index]

    axes[0].bar(range(len(drift_counts)), drift_counts.values, color=colors)
    axes[0].set_xticks(range(len(drift_counts)))
    axes[0].set_xticklabels(drift_counts.index)
    axes[0].set_title('Feature Drift Summary', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Feature Count', fontsize=12)

    for i, v in enumerate(drift_counts.values):
        axes[0].text(i, v + 0.2, str(v), ha='center', fontweight='bold')

    # P-value distribution
    axes[1].hist(drift_df['P_Value'], bins=20, color='#3498db', edgecolor='black')
    axes[1].axvline(0.05, color='red', linestyle='--', linewidth=2, label='Threshold (0.05)')
    axes[1].set_xlabel('P-Value', fontsize=12)
    axes[1].set_ylabel('Frequency', fontsize=12)
    axes[1].set_title('Drift P-Value Distribution', fontsize=14, fontweight='bold')
    axes[1].legend()

    plt.tight_layout()
    return fig

def generate_fraud_pattern_analysis(df, target='isFraud'):
    """Analyze fraud patterns across features"""
    fraud_data = df[df[target] == 1]
    genuine_data = df[df[target] == 0]

    patterns = {
        'total_transactions': int(len(df)),
        'fraud_count': int(len(fraud_data)),
        'fraud_rate': float(len(fraud_data) / len(df) if len(df) > 0 else 0),
        'patterns': {}
    }

    # Categorical feature patterns
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if col != target:
            fraud_dist = fraud_data[col].value_counts(normalize=True).head(3).to_dict()
            patterns['patterns'][col] = {
                'top_fraud_values': {str(k): float(v) for k, v in fraud_dist.items()}
            }

    # Numerical feature patterns
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    for col in numerical_cols:
        if col != target:
            patterns['patterns'][col] = {
                'fraud_mean': float(fraud_data[col].mean()) if len(fraud_data) > 0 else 0.0,
                'genuine_mean': float(genuine_data[col].mean()) if len(genuine_data) > 0 else 0.0,
                'fraud_std': float(fraud_data[col].std()) if len(fraud_data) > 0 else 0.0
            }

    return patterns
