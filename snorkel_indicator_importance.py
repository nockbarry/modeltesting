import numpy as np
import pandas as pd
from typing import List, Dict, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
from snorkel.labeling import LabelModel
from snorkel.labeling.model import LabelModel


class SnorkelExplainer:
    """
    Multiple techniques to explain Snorkel Label Model predictions.
    """
    
    def __init__(self, label_model: LabelModel, lf_names: List[str], 
                 positive_lfs: List[int], negative_lfs: List[int]):
        """
        Args:
            label_model: Trained Snorkel LabelModel
            lf_names: List of labeling function names
            positive_lfs: Indices of LFs that vote positive (1)
            negative_lfs: Indices of LFs that vote negative (0)
        """
        self.label_model = label_model
        self.lf_names = lf_names
        self.positive_lfs = positive_lfs
        self.negative_lfs = negative_lfs
        self.weights = label_model.get_weights()
    
    def explain_single_prediction(self, L_row: np.ndarray, idx: int = None) -> pd.DataFrame:
        """
        Technique 1: Voting Analysis
        Show which labeling functions fired and their learned weights.
        
        Args:
            L_row: Single row from label matrix (130 LF outputs)
            idx: Optional index for display
            
        Returns:
            DataFrame with LF analysis
        """
        results = []
        
        for i, (lf_name, vote) in enumerate(zip(self.lf_names, L_row)):
            if vote != -1:  # -1 means abstain in Snorkel
                weight = self.weights[i] if i < len(self.weights) else 0
                lf_type = "Positive" if i in self.positive_lfs else "Negative"
                
                results.append({
                    'LF_Name': lf_name,
                    'LF_Index': i,
                    'Vote': vote,
                    'Type': lf_type,
                    'Learned_Weight': weight,
                    'Weighted_Vote': vote * weight
                })
        
        df = pd.DataFrame(results)
        if len(df) > 0:
            df = df.sort_values('Weighted_Vote', ascending=False)
        
        print(f"\n{'='*60}")
        print(f"Prediction Explanation {f'for instance {idx}' if idx is not None else ''}")
        print(f"{'='*60}")
        print(f"Active LFs: {len(df)}/{len(self.lf_names)}")
        print(f"\nTop Contributing LFs:")
        print(df.head(10).to_string(index=False))
        
        return df
    
    def weighted_vote_analysis(self, L_row: np.ndarray) -> Dict:
        """
        Technique 2: Weighted Vote Contribution
        Calculate the total weighted contribution from positive vs negative LFs.
        
        Args:
            L_row: Single row from label matrix
            
        Returns:
            Dictionary with vote breakdown
        """
        positive_contribution = 0
        negative_contribution = 0
        abstain_count = 0
        
        for i, vote in enumerate(L_row):
            if vote == -1:
                abstain_count += 1
            else:
                weight = self.weights[i] if i < len(self.weights) else 0
                if i in self.positive_lfs:
                    positive_contribution += vote * weight
                elif i in self.negative_lfs:
                    negative_contribution += vote * weight
        
        total = positive_contribution + negative_contribution
        
        analysis = {
            'positive_contribution': positive_contribution,
            'negative_contribution': negative_contribution,
            'total_weighted_vote': total,
            'abstain_count': abstain_count,
            'positive_ratio': positive_contribution / total if total != 0 else 0
        }
        
        print(f"\n{'='*60}")
        print("Weighted Vote Breakdown")
        print(f"{'='*60}")
        print(f"Positive LFs contribution: {positive_contribution:.4f}")
        print(f"Negative LFs contribution: {negative_contribution:.4f}")
        print(f"Net weighted vote: {total:.4f}")
        print(f"Abstained LFs: {abstain_count}")
        print(f"Positive ratio: {analysis['positive_ratio']:.2%}")
        
        return analysis
    
    def counterfactual_analysis(self, L_matrix: np.ndarray, idx: int, 
                                top_n: int = 5) -> pd.DataFrame:
        """
        Technique 3: Counterfactual Analysis
        Show how prediction would change if we removed each active LF.
        
        Args:
            L_matrix: Full label matrix
            idx: Index of instance to explain
            top_n: Number of top influential LFs to show
            
        Returns:
            DataFrame with counterfactual predictions
        """
        original_pred = self.label_model.predict(L_matrix[idx:idx+1], return_probs=True)
        original_prob = original_pred[0][1]  # Probability of positive class
        
        results = []
        L_row = L_matrix[idx].copy()
        
        for i, vote in enumerate(L_row):
            if vote != -1:  # Only analyze active LFs
                # Create counterfactual by removing this LF
                L_counterfactual = L_row.copy()
                L_counterfactual[i] = -1  # Set to abstain
                
                # Get new prediction
                new_pred = self.label_model.predict(
                    L_counterfactual.reshape(1, -1), 
                    return_probs=True
                )
                new_prob = new_pred[0][1]
                
                impact = original_prob - new_prob
                
                results.append({
                    'LF_Name': self.lf_names[i],
                    'LF_Index': i,
                    'Original_Prob': original_prob,
                    'Without_LF_Prob': new_prob,
                    'Impact': impact,
                    'Abs_Impact': abs(impact)
                })
        
        df = pd.DataFrame(results)
        if len(df) > 0:
            df = df.sort_values('Abs_Impact', ascending=False)
        
        print(f"\n{'='*60}")
        print(f"Counterfactual Analysis for Instance {idx}")
        print(f"{'='*60}")
        print(f"Original prediction probability: {original_prob:.4f}")
        print(f"\nTop {top_n} Most Influential LFs (by removal impact):")
        print(df.head(top_n).to_string(index=False))
        
        return df
    
    def lf_agreement_analysis(self, L_row: np.ndarray) -> Dict:
        """
        Technique 4: Agreement Analysis
        Analyze agreement/conflict patterns among active LFs.
        
        Args:
            L_row: Single row from label matrix
            
        Returns:
            Dictionary with agreement statistics
        """
        active_lfs = []
        active_votes = []
        active_types = []
        
        for i, vote in enumerate(L_row):
            if vote != -1:
                active_lfs.append(i)
                active_votes.append(vote)
                active_types.append("Positive" if i in self.positive_lfs else "Negative")
        
        if len(active_votes) == 0:
            return {'message': 'No active LFs'}
        
        active_votes = np.array(active_votes)
        
        analysis = {
            'total_active': len(active_votes),
            'positive_lf_votes': sum(1 for t in active_types if t == "Positive"),
            'negative_lf_votes': sum(1 for t in active_types if t == "Negative"),
            'vote_variance': np.var(active_votes),
            'unanimous': len(set(active_votes)) == 1,
            'majority_vote': 1 if np.mean(active_votes) > 0.5 else 0
        }
        
        print(f"\n{'='*60}")
        print("Agreement Analysis")
        print(f"{'='*60}")
        print(f"Active LFs: {analysis['total_active']}")
        print(f"Positive-type LFs voting: {analysis['positive_lf_votes']}")
        print(f"Negative-type LFs voting: {analysis['negative_lf_votes']}")
        print(f"Vote variance: {analysis['vote_variance']:.4f}")
        print(f"Unanimous: {analysis['unanimous']}")
        print(f"Majority vote: {analysis['majority_vote']}")
        
        return analysis
    
    def visualize_explanation(self, L_row: np.ndarray, idx: int = None, 
                             top_n: int = 15):
        """
        Technique 5: Visual Explanation
        Create visualizations of LF contributions.
        
        Args:
            L_row: Single row from label matrix
            idx: Optional index for display
            top_n: Number of top LFs to visualize
        """
        df = self.explain_single_prediction(L_row, idx)
        
        if len(df) == 0:
            print("No active LFs to visualize")
            return
        
        # Take top N by absolute weighted vote
        df_top = df.head(top_n).copy()
        
        fig, axes = plt.subplots(2, 1, figsize=(12, 10))
        
        # Plot 1: Weighted votes by LF
        colors = ['green' if t == 'Positive' else 'red' 
                  for t in df_top['Type']]
        axes[0].barh(df_top['LF_Name'], df_top['Weighted_Vote'], color=colors, alpha=0.7)
        axes[0].set_xlabel('Weighted Vote Contribution')
        axes[0].set_title(f'Top {top_n} LF Contributions {f"(Instance {idx})" if idx else ""}')
        axes[0].axvline(x=0, color='black', linestyle='--', linewidth=0.8)
        axes[0].grid(axis='x', alpha=0.3)
        
        # Plot 2: Learned weights
        axes[1].barh(df_top['LF_Name'], df_top['Learned_Weight'], 
                     color='steelblue', alpha=0.7)
        axes[1].set_xlabel('Learned Weight')
        axes[1].set_title('Learned Weights of Active LFs')
        axes[1].grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def full_explanation_report(self, L_matrix: np.ndarray, idx: int):
        """
        Generate a comprehensive explanation using all techniques.
        
        Args:
            L_matrix: Full label matrix
            idx: Index of instance to explain
        """
        L_row = L_matrix[idx]
        
        print(f"\n{'#'*60}")
        print(f"COMPREHENSIVE EXPLANATION FOR INSTANCE {idx}")
        print(f"{'#'*60}")
        
        # Get model prediction
        pred = self.label_model.predict(L_matrix[idx:idx+1], return_probs=True)
        pred_label = self.label_model.predict(L_matrix[idx:idx+1])[0]
        pred_prob = pred[0][1]
        
        print(f"\nModel Prediction: {pred_label}")
        print(f"Predicted Probability (positive class): {pred_prob:.4f}")
        
        # Run all techniques
        print("\n" + "="*60)
        print("TECHNIQUE 1: Voting Analysis")
        df_votes = self.explain_single_prediction(L_row, idx)
        
        print("\n" + "="*60)
        print("TECHNIQUE 2: Weighted Vote Contribution")
        weighted_analysis = self.weighted_vote_analysis(L_row)
        
        print("\n" + "="*60)
        print("TECHNIQUE 3: Agreement Analysis")
        agreement = self.lf_agreement_analysis(L_row)
        
        print("\n" + "="*60)
        print("TECHNIQUE 4: Counterfactual Analysis")
        df_counterfactual = self.counterfactual_analysis(L_matrix, idx)
        
        print("\n" + "="*60)
        print("TECHNIQUE 5: Visual Explanation")
        self.visualize_explanation(L_row, idx)
        
        return {
            'prediction': pred_label,
            'probability': pred_prob,
            'votes_df': df_votes,
            'weighted_analysis': weighted_analysis,
            'agreement': agreement,
            'counterfactual_df': df_counterfactual
        }


# Example usage
if __name__ == "__main__":
    """
    Example of how to use the SnorkelExplainer
    """
    
    # Assuming you have:
    # - label_model: your trained Snorkel LabelModel
    # - L_train: your label matrix (n_samples x 130)
    # - lf_names: list of 130 LF names
    # - positive_lfs: list of indices for positive LFs
    # - negative_lfs: list of indices for negative LFs
    
    # Example setup (replace with your actual data)
    """
    lf_names = [f"LF_{i}" for i in range(130)]
    positive_lfs = list(range(65))  # First 65 are positive
    negative_lfs = list(range(65, 130))  # Last 65 are negative
    
    explainer = SnorkelExplainer(
        label_model=label_model,
        lf_names=lf_names,
        positive_lfs=positive_lfs,
        negative_lfs=negative_lfs
    )
    
    # Explain a single instance
    instance_idx = 0
    results = explainer.full_explanation_report(L_train, instance_idx)
    
    # Or use individual techniques
    explainer.explain_single_prediction(L_train[instance_idx])
    explainer.weighted_vote_analysis(L_train[instance_idx])
    explainer.counterfactual_analysis(L_train, instance_idx)
    explainer.visualize_explanation(L_train[instance_idx], instance_idx)
    """
    
    print("SnorkelExplainer class defined. See usage examples in main block.")
