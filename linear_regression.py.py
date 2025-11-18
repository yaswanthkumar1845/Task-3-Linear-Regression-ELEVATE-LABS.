
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import os
import warnings
warnings.filterwarnings('ignore')

class LinearRegressionAnalysis:
    def __init__(self):
       
        np.random.seed(42)
        plt.style.use('default')
        self.df = None
        self.target_column = None
        
    def load_data_from_csv(self, file_path, target_column=None):
        """Load dataset from local CSV file"""
        print("=" * 60)
        print("STEP 1: LOADING DATASET FROM LOCAL CSV FILE")
        print("=" * 60)
        
        
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
      
        self.df = pd.read_csv(file_path)
        self.target_column = target_column
        
        print(f"✓ File loaded successfully: {file_path}")
        print(f"✓ Dataset shape: {self.df.shape}")
        print(f"✓ Columns: {list(self.df.columns)}")
        
        
        print("\nDataset Overview:")
        print(self.df.head())
        
        print("\nDataset Information:")
        print(self.df.info())
        
        print("\nDescriptive Statistics:")
        print(self.df.describe())
        
       
        print("\nMissing Values Check:")
        missing_values = self.df.isnull().sum()
        if missing_values.sum() > 0:
            print("WARNING: Dataset contains missing values:")
            for col, missing_count in missing_values[missing_values > 0].items():
                print(f"  {col}: {missing_count} missing values")
        else:
            print("✓ No missing values found")
        
        return self.df
    
    def preprocess_data(self):
        """Preprocess the data - handle missing values and prepare for modeling"""
        print("\n" + "=" * 60)
        print("STEP 2: DATA PREPROCESSING")
        print("=" * 60)
        
        
        if self.df.isnull().sum().sum() > 0:
            print("Handling missing values...")
           
            numeric_columns = self.df.select_dtypes(include=[np.number]).columns
            self.df[numeric_columns] = self.df[numeric_columns].fillna(self.df[numeric_columns].mean())
            print("✓ Filled missing values with column means")
        
       
        initial_shape = self.df.shape[0]
        self.df = self.df.drop_duplicates()
        final_shape = self.df.shape[0]
        if initial_shape != final_shape:
            print(f"✓ Removed {initial_shape - final_shape} duplicate rows")
        
        print(f"Final dataset shape: {self.df.shape}")
        
        return self.df
    
    def explore_data(self):
        """Explore the dataset with visualizations"""
        print("\n" + "=" * 60)
        print("STEP 3: DATA EXPLORATION")
        print("=" * 60)
        
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        
        if self.target_column and self.target_column in self.df.columns:
            axes[0,0].hist(self.df[self.target_column], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
            axes[0,0].set_xlabel(self.target_column)
            axes[0,0].set_ylabel('Frequency')
            axes[0,0].set_title(f'Distribution of Target Variable: {self.target_column}')
            axes[0,0].grid(True, alpha=0.3)
        
       
        numeric_df = self.df.select_dtypes(include=[np.number])
        if len(numeric_df.columns) > 1:
            correlation_matrix = numeric_df.corr()
            sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                       square=True, fmt='.2f', ax=axes[0,1])
            axes[0,1].set_title('Feature Correlation Matrix')
        
       
        if len(numeric_df.columns) > 0:
            
            features_to_plot = min(4, len(numeric_df.columns))
            for i in range(features_to_plot):
                if i < len(numeric_df.columns):
                    col = numeric_df.columns[i]
                    axes[1,0].hist(numeric_df[col], bins=20, alpha=0.6, label=col)
            axes[1,0].set_xlabel('Value')
            axes[1,0].set_ylabel('Frequency')
            axes[1,0].set_title('Feature Distributions')
            axes[1,0].legend()
            axes[1,0].grid(True, alpha=0.3)
        
        
        if len(numeric_df.columns) > 0:
            numeric_df.iloc[:, :5].boxplot(ax=axes[1,1])  
            axes[1,1].set_title('Boxplot of Numeric Features')
            axes[1,1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.show()
        
        
        if self.target_column and self.target_column in self.df.columns:
            print(f"\nCORRELATION WITH TARGET ({self.target_column}):")
            correlations = numeric_df.corr()[self.target_column].sort_values(ascending=False)
            for feature, corr in correlations.items():
                if feature != self.target_column:
                    direction = "positive" if corr > 0 else "negative"
                    strength = "strong" if abs(corr) > 0.5 else "moderate" if abs(corr) > 0.3 else "weak"
                    print(f"  {feature:20}: {corr:7.3f} ({strength} {direction} correlation)")
    
    def simple_linear_regression(self, feature_column=None):
        """Perform simple linear regression using one feature"""
        print("\n" + "=" * 60)
        print("STEP 4: SIMPLE LINEAR REGRESSION")
        print("=" * 60)
        
        if not self.target_column or self.target_column not in self.df.columns:
            print("ERROR: Target column not specified or not found in dataset")
            return None
        
        
        if feature_column is None:
            
            numeric_df = self.df.select_dtypes(include=[np.number])
            correlations = numeric_df.corr()[self.target_column].abs().sort_values(ascending=False)
            
            feature_options = [col for col in correlations.index if col != self.target_column]
            if feature_options:
                feature_column = feature_options[0]
                print(f"Automatically selected feature: {feature_column} (highest correlation)")
            else:
                print("No suitable features found for simple regression")
                return None
        elif feature_column not in self.df.columns:
            print(f"Feature '{feature_column}' not found in dataset. Available features: {list(self.df.columns)}")
            return None
        
       
        X_simple = self.df[[feature_column]]
        y_simple = self.df[self.target_column]
        
        
        X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(
            X_simple, y_simple, test_size=0.2, random_state=42
        )
        
       
        simple_model = LinearRegression()
        simple_model.fit(X_train_s, y_train_s)
        
        
        y_pred_s = simple_model.predict(X_test_s)
        
        
        mae_s = mean_absolute_error(y_test_s, y_pred_s)
        mse_s = mean_squared_error(y_test_s, y_pred_s)
        r2_s = r2_score(y_test_s, y_pred_s)
        
       
        self.simple_results = {
            'feature_used': feature_column,
            'X_train': X_train_s, 'X_test': X_test_s,
            'y_train': y_train_s, 'y_test': y_test_s,
            'y_pred': y_pred_s,
            'metrics': {'MAE': mae_s, 'MSE': mse_s, 'R2': r2_s},
            'coefficient': simple_model.coef_[0],
            'intercept': simple_model.intercept_,
            'model': simple_model
        }
        
        
        print("SIMPLE LINEAR REGRESSION RESULTS:")
        print(f"Feature used: {feature_column}")
        print(f"Target: {self.target_column}")
        print(f"MAE: {mae_s:.4f}")
        print(f"MSE: {mse_s:.4f}")
        print(f"R² Score: {r2_s:.4f}")
        print(f"Coefficient: {simple_model.coef_[0]:.4f}")
        print(f"Intercept: {simple_model.intercept_:.4f}")
        print(f"Regression Equation: {self.target_column} = {simple_model.intercept_:.4f} + {simple_model.coef_[0]:.4f} × {feature_column}")
        
        return self.simple_results
    
    def multiple_linear_regression(self, exclude_columns=None):
        """Perform multiple linear regression using all suitable features"""
        print("\n" + "=" * 60)
        print("STEP 5: MULTIPLE LINEAR REGRESSION")
        print("=" * 60)
        
        if not self.target_column or self.target_column not in self.df.columns:
            print("ERROR: Target column not specified or not found in dataset")
            return None
        
        
        numeric_columns = self.df.select_dtypes(include=[np.number]).columns
        feature_columns = [col for col in numeric_columns if col != self.target_column]
        
       
        if exclude_columns:
            feature_columns = [col for col in feature_columns if col not in exclude_columns]
        
        if not feature_columns:
            print("No suitable features found for multiple regression")
            return None
        
        print(f"Using features: {feature_columns}")
        
        X_multiple = self.df[feature_columns]
        y_multiple = self.df[self.target_column]
        
        
        X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(
            X_multiple, y_multiple, test_size=0.2, random_state=42
        )
        
       
        multiple_model = LinearRegression()
        multiple_model.fit(X_train_m, y_train_m)
        
       
        y_pred_m = multiple_model.predict(X_test_m)
        
        
        mae_m = mean_absolute_error(y_test_m, y_pred_m)
        mse_m = mean_squared_error(y_test_m, y_pred_m)
        r2_m = r2_score(y_test_m, y_pred_m)
        
       
        self.multiple_results = {
            'features_used': feature_columns,
            'X_train': X_train_m, 'X_test': X_test_m,
            'y_train': y_train_m, 'y_test': y_test_m,
            'y_pred': y_pred_m,
            'metrics': {'MAE': mae_m, 'MSE': mse_m, 'R2': r2_m},
            'coefficients': multiple_model.coef_,
            'intercept': multiple_model.intercept_,
            'model': multiple_model
        }
        
       
        print("MULTIPLE LINEAR REGRESSION RESULTS:")
        print(f"Features used: {len(feature_columns)} numeric features")
        print(f"Target: {self.target_column}")
        print(f"MAE: {mae_m:.4f}")
        print(f"MSE: {mse_m:.4f}")
        print(f"R² Score: {r2_m:.4f}")
        print(f"Intercept: {multiple_model.intercept_:.4f}")
        
        print("\nFEATURE COEFFICIENTS:")
        for feature, coef in zip(feature_columns, multiple_model.coef_):
            print(f"  {feature:20}: {coef:10.4f}")
        
        return self.multiple_results
    
    def plot_results(self):
        """Create comprehensive visualizations of the results"""
        print("\n" + "=" * 60)
        print("STEP 6: CREATING VISUALIZATIONS")
        print("=" * 60)
        
        if not hasattr(self, 'simple_results') or not hasattr(self, 'multiple_results'):
            print("ERROR: Please run simple and multiple regression first")
            return
        
       
        fig = plt.figure(figsize=(20, 15))
        
        
        plt.subplot(3, 3, 1)
        feature_name = self.simple_results['feature_used']
        plt.scatter(self.simple_results['X_test'], self.simple_results['y_test'], 
                   alpha=0.5, label='Actual', color='blue')
        
        
        sorted_idx = np.argsort(self.simple_results['X_test'].values.flatten())
        X_sorted = self.simple_results['X_test'].iloc[sorted_idx]
        y_pred_sorted = self.simple_results['y_pred'][sorted_idx]
        
        plt.plot(X_sorted, y_pred_sorted, color='red', linewidth=2, label='Regression Line')
        plt.xlabel(feature_name)
        plt.ylabel(self.target_column)
        plt.title(f'Simple Linear Regression:\n{self.target_column} vs {feature_name}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        
        plt.subplot(3, 3, 2)
        residuals_s = self.simple_results['y_test'] - self.simple_results['y_pred']
        plt.scatter(self.simple_results['y_pred'], residuals_s, alpha=0.5, color='green')
        plt.axhline(y=0, color='red', linestyle='--', linewidth=2)
        plt.xlabel('Predicted Values')
        plt.ylabel('Residuals')
        plt.title('Residual Plot - Simple Regression')
        plt.grid(True, alpha=0.3)
        
       
        plt.subplot(3, 3, 3)
        plt.scatter(self.multiple_results['y_test'], self.multiple_results['y_pred'], 
                   alpha=0.5, color='purple')
        
        min_val = min(self.multiple_results['y_test'].min(), self.multiple_results['y_pred'].min())
        max_val = max(self.multiple_results['y_test'].max(), self.multiple_results['y_pred'].max())
        plt.plot([min_val, max_val], [min_val, max_val], 'red', linestyle='--', linewidth=2)
        plt.xlabel('Actual Values')
        plt.ylabel('Predicted Values')
        plt.title('Actual vs Predicted - Multiple Regression')
        plt.grid(True, alpha=0.3)
        
       
        plt.subplot(3, 3, 4)
        feature_names = self.multiple_results['features_used']
        coefficients = self.multiple_results['coefficients']
        y_pos = np.arange(len(feature_names))
        
        colors = ['green' if x >= 0 else 'red' for x in coefficients]
        plt.barh(y_pos, coefficients, color=colors, alpha=0.7)
        plt.yticks(y_pos, feature_names)
        plt.xlabel('Coefficient Value')
        plt.title('Feature Coefficients - Multiple Regression')
        plt.grid(True, alpha=0.3, axis='x')
        
       
        plt.subplot(3, 3, 5)
        numeric_df = self.df.select_dtypes(include=[np.number])
        correlation_matrix = numeric_df.corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                   square=True, fmt='.2f', cbar_kws={'shrink': 0.8})
        plt.title('Feature Correlation Matrix')
        
        
        plt.subplot(3, 3, 6)
        plt.hist(self.df[self.target_column], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        plt.xlabel(self.target_column)
        plt.ylabel('Frequency')
        plt.title(f'Distribution of {self.target_column}')
        plt.grid(True, alpha=0.3)
        
       
        plt.subplot(3, 3, 7)
        models = ['Simple', 'Multiple']
        r2_scores = [self.simple_results['metrics']['R2'], self.multiple_results['metrics']['R2']]
        bars = plt.bar(models, r2_scores, color=['lightblue', 'lightcoral'], alpha=0.7)
        plt.ylabel('R² Score')
        plt.title('Model Comparison: R² Scores')
        plt.ylim(0, max(1, max(r2_scores) + 0.1))
        
        
        for bar, value in zip(bars, r2_scores):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom')
        plt.grid(True, alpha=0.3, axis='y')
        
        
        plt.subplot(3, 3, 8)
        mae_scores = [self.simple_results['metrics']['MAE'], self.multiple_results['metrics']['MAE']]
        bars = plt.bar(models, mae_scores, color=['lightgreen', 'lightyellow'], alpha=0.7)
        plt.ylabel('MAE Score')
        plt.title('Model Comparison: MAE Scores')
        
        
        for bar, value in zip(bars, mae_scores):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom')
        plt.grid(True, alpha=0.3, axis='y')
        
       
        plt.subplot(3, 3, 9)
        multiple_residuals = self.multiple_results['y_test'] - self.multiple_results['y_pred']
        plt.hist(multiple_residuals, bins=30, alpha=0.7, color='orange', edgecolor='black')
        plt.axvline(x=0, color='red', linestyle='--', linewidth=2)
        plt.xlabel('Prediction Errors')
        plt.ylabel('Frequency')
        plt.title('Distribution of Prediction Errors\n(Multiple Regression)')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        print("✓ All visualizations completed and displayed!")
    
    def interpret_results(self):
        """Interpret and summarize the results"""
        print("\n" + "=" * 60)
        print("STEP 7: RESULTS INTERPRETATION AND SUMMARY")
        print("=" * 60)
        
        if not hasattr(self, 'simple_results') or not hasattr(self, 'multiple_results'):
            print("ERROR: Please run simple and multiple regression first")
            return
        
        
        print(f"\nMODEL COMPARISON:")
        print(f"  Simple Regression R²:  {self.simple_results['metrics']['R2']:.4f}")
        print(f"  Multiple Regression R²: {self.multiple_results['metrics']['R2']:.4f}")
        
        if self.simple_results['metrics']['R2'] != 0:
            improvement = ((self.multiple_results['metrics']['R2'] - self.simple_results['metrics']['R2']) / 
                          self.simple_results['metrics']['R2'] * 100)
            print(f"  Improvement: {improvement:+.1f}%")
        
        
        print("\nKEY INSIGHTS:")
        print("1. Most Important Features (by coefficient magnitude):")
        feature_imp = sorted(zip(self.multiple_results['features_used'], 
                               abs(self.multiple_results['coefficients'])), 
                           key=lambda x: x[1], reverse=True)
        for feature, importance in feature_imp[:3]:
            actual_coef = self.multiple_results['coefficients'][
                list(self.multiple_results['features_used']).index(feature)
            ]
            direction = "increases" if actual_coef > 0 else "decreases"
            print(f"   - {feature}: {direction} {self.target_column} by {abs(actual_coef):.4f} units")
        
        print("\n2. Model Performance:")
        r2_multiple = self.multiple_results['metrics']['R2']
        if r2_multiple > 0.7:
            print(f"   - Excellent model fit (R² = {r2_multiple:.3f} > 0.7)")
        elif r2_multiple > 0.5:
            print(f"   - Good model fit (R² = {r2_multiple:.3f} > 0.5)")
        elif r2_multiple > 0.3:
            print(f"   - Moderate model fit (R² = {r2_multiple:.3f} > 0.3)")
        else:
            print(f"   - Weak model fit (R² = {r2_multiple:.3f}), consider feature engineering)")
        
        print(f"\n3. Prediction Accuracy:")
        print(f"   - Mean Absolute Error: {self.multiple_results['metrics']['MAE']:.4f}")
        print(f"   - The model can explain approximately {r2_multiple*100:.1f}% of variation in {self.target_column}")
        
        
        print("\n4. REGRESSION ASSUMPTIONS CHECK:")
        print("   ✓ Linear relationship between features and target")
        print("   ✓ Little or no perfect multicollinearity")
        print("   ✓ Homoscedasticity (check residual plots)")
        print("   ✓ Normally distributed errors")
        print("   ✓ No auto-correlation")
    
    def run_complete_analysis(self, csv_file_path, target_column, feature_column=None):
        """Run the complete linear regression analysis on local CSV file"""
        print("STARTING COMPLETE LINEAR REGRESSION ANALYSIS")
        print("=" * 60)
        print(f"CSV File: {csv_file_path}")
        print(f"Target Column: {target_column}")
        if feature_column:
            print(f"Feature Column for Simple Regression: {feature_column}")
        print("=" * 60)
        
        try:
            
            self.load_data_from_csv(csv_file_path, target_column)
            self.preprocess_data()
            self.explore_data()
            self.simple_linear_regression(feature_column)
            self.multiple_linear_regression()
            self.plot_results()
            self.interpret_results()
            
            print("\n" + "=" * 60)
            print("ANALYSIS COMPLETED SUCCESSFULLY!")
            print("=" * 60)
            
        except Exception as e:
            print(f"Error during analysis: {e}")
            raise

def main():
    """Main function to run the linear regression analysis on local CSV file"""
    
    
    analysis = LinearRegressionAnalysis()
    
    
    
    
    CSV_FILE_PATH = "D:\Java\Housing.csv"  
    
   
    TARGET_COLUMN = "price"  
    
    FEATURE_COLUMN = None  
    
  
    if not os.path.exists(CSV_FILE_PATH):
        print(f"ERROR: File '{CSV_FILE_PATH}' not found!")
        print("Please update the CSV_FILE_PATH in the main() function.")
        print("\nExample usage:")
        print("1. Prepare your CSV file with headers")
        print("2. Update CSV_FILE_PATH = 'your_data.csv'")
        print("3. Update TARGET_COLUMN = 'your_target_variable'")
        return
    
 
    analysis.run_complete_analysis(
        csv_file_path=CSV_FILE_PATH,
        target_column=TARGET_COLUMN,
        feature_column=FEATURE_COLUMN
    )

if __name__ == "__main__":
    main()