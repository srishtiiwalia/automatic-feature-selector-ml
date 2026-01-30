import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, chi2, RFE, SelectFromModel
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier
from collections import Counter

def preprocess_dataset(dataset_path):
    df = pd.read_csv(dataset_path)
    numcols = ['Overall', 'Crossing', 'Finishing', 'ShortPassing', 'Dribbling', 'LongPassing', 'BallControl',
               'Acceleration', 'SprintSpeed', 'Agility', 'Stamina', 'Volleys', 'FKAccuracy', 'Reactions', 
               'Balance', 'ShotPower', 'Strength', 'LongShots', 'Aggression', 'Interceptions']
    catcols = ['Preferred Foot', 'Position', 'Body Type', 'Nationality', 'Weak Foot']

    df = df[numcols + catcols]
    df = pd.concat([df[numcols], pd.get_dummies(df[catcols])], axis=1)
    df = df.dropna()

    y = df['Overall'] >= 87
    X = df.drop(columns=['Overall'])
    num_feats = 30
    return X, y, num_feats

def cor_selector(X, y, num_feats):
    cor_list = []
    feature_name = X.columns.tolist()
    for i in feature_name:
        cor = np.corrcoef(X[i], y)[0, 1]
        cor_list.append(cor)
    cor_list = [0 if np.isnan(i) else i for i in cor_list]
    cor_feature = X.iloc[:, np.argsort(np.abs(cor_list))[-num_feats:]].columns.tolist()
    cor_support = [True if i in cor_feature else False for i in feature_name]
    return cor_support, cor_feature

def chi_squared_selector(X, y, num_feats):
    X_norm = MinMaxScaler().fit_transform(X)
    chi_selector = SelectKBest(chi2, k=num_feats)
    chi_selector.fit(X_norm, y)
    chi_support = chi_selector.get_support()
    chi_feature = X.loc[:, chi_support].columns.tolist()
    return chi_support, chi_feature

def rfe_selector(X, y, num_feats):
    X_norm = MinMaxScaler().fit_transform(X)
    rfe_selector = RFE(estimator=LogisticRegression(), n_features_to_select=num_feats, step=10, verbose=0)
    rfe_selector.fit(X_norm, y)
    rfe_support = rfe_selector.get_support()
    rfe_feature = X.loc[:, rfe_support].columns.tolist()
    return rfe_support, rfe_feature

def embedded_log_reg_selector(X, y, num_feats):
    X_norm = MinMaxScaler().fit_transform(X)
    embedded_lr_selector = SelectFromModel(LogisticRegression(penalty="l2"), max_features=num_feats)
    embedded_lr_selector.fit(X_norm, y)
    embedded_lr_support = embedded_lr_selector.get_support()
    embedded_lr_feature = X.loc[:, embedded_lr_support].columns.tolist()
    return embedded_lr_support, embedded_lr_feature

def embedded_rf_selector(X, y, num_feats):
    embedded_rf_selector = SelectFromModel(RandomForestClassifier(n_estimators=100), max_features=num_feats)
    embedded_rf_selector.fit(X, y)
    embedded_rf_support = embedded_rf_selector.get_support()
    embedded_rf_feature = X.loc[:, embedded_rf_support].columns.tolist()
    return embedded_rf_support, embedded_rf_feature

def embedded_lgbm_selector(X, y, num_feats):
    lgbc = LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=32, colsample_bytree=0.2, 
                          reg_alpha=3, reg_lambda=1, min_split_gain=0.01, min_child_weight=40, verbose=-1)
    embedded_lgbm_selector = SelectFromModel(lgbc, max_features=num_feats)
    embedded_lgbm_selector.fit(X, y)
    embedded_lgbm_support = embedded_lgbm_selector.get_support()
    embedded_lgbm_feature = X.loc[:, embedded_lgbm_support].columns.tolist()
    return embedded_lgbm_support, embedded_lgbm_feature

def autoFeatureSelector(dataset_path, methods=[]):
    X, y, num_feats = preprocess_dataset(dataset_path)
    all_selected_features = []

    if 'pearson' in methods:
        _, features = cor_selector(X, y, num_feats)
        all_selected_features.extend(features)
    if 'chi-square' in methods:
        _, features = chi_squared_selector(X, y, num_feats)
        all_selected_features.extend(features)
    if 'rfe' in methods:
        _, features = rfe_selector(X, y, num_feats)
        all_selected_features.extend(features)
    if 'log-reg' in methods:
        _, features = embedded_log_reg_selector(X, y, num_feats)
        all_selected_features.extend(features)
    if 'rf' in methods:
        _, features = embedded_rf_selector(X, y, num_feats)
        all_selected_features.extend(features)
    if 'lgbm' in methods:
        _, features = embedded_lgbm_selector(X, y, num_feats)
        all_selected_features.extend(features)

    counts = Counter(all_selected_features)
    threshold = len(methods) / 2
    best_features = [feat for feat, count in counts.items() if count >= threshold]
    
    return sorted(best_features, key=lambda x: counts[x], reverse=True)

if __name__ == "__main__":
    # Example usage:
    dataset = "fifa19.csv"
    methods_to_try = ['pearson', 'chi-square', 'rfe', 'log-reg', 'rf', 'lgbm']
    best = autoFeatureSelector(dataset, methods=methods_to_try)
    print("Best features by consensus:")
    print(best)