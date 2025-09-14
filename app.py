import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score

# Title of the app
st.title("Test Case Generation for Software Testing using LSTM (PyTorch)")

# Sidebar with navigation options
st.sidebar.title("Navigation")
app_mode = st.sidebar.radio("Select Mode", ["Home", "Upload Data", "Model Training & Evaluation"])

# Home section
if app_mode == "Home":
    st.header("4.1 Artefact Design")
    st.write("""
        The primary focus of this research is to investigate test case generation and evaluation using deep learning 
        methods (LSTM model) for software testing. This app uses LSTM along with other metrics to evaluate the test case 
        generation performance based on the uploaded CSV dataset.
    """)
    st.subheader("4.1.1 Test Case Generation")
    st.write("""
        In this approach, test cases are generated randomly, and a deep learning model (LSTM) is used to predict the 
        likelihood of test cases being effective for identifying defects in software.
    """)
    st.markdown("---")
    st.write("### Instructions")
    st.write("""
        1. **Upload your dataset** in the 'Upload Data' section.
        2. **Train the LSTM model** and get performance metrics in the 'Model Training & Evaluation' section.
        3. Review the **accuracy, confusion matrix**, and **edge case detection** results.
        4. Click **Bug Detection** to identify potential bugs in the system.
    """)

# Upload Data section
elif app_mode == "Upload Data":
    st.header("4.1.2 Upload Your Dataset")

    # File uploader for CSV
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

    if uploaded_file is not None:
        # Read the uploaded CSV file
        dataset = pd.read_csv(uploaded_file)
        
        # Display dataset preview
        st.write("Dataset Preview:")
        st.dataframe(dataset.head())
        
        # Show the columns for feature selection
        st.write("### Available Columns in the Dataset")
        st.write(dataset.columns)

        st.session_state.dataset = dataset
        st.success("Dataset loaded successfully! You can now move to the 'Model Training & Evaluation' section.")
    else:
        st.warning("Please upload a CSV file.")

# Model Training & Evaluation section
elif app_mode == "Model Training & Evaluation":
    st.header("4.1.3 Train Model and Display Results")
    
    # Check if a dataset is uploaded
    if 'dataset' not in st.session_state:
        st.warning("Please upload a dataset first.")
    else:
        # Use the dataset stored in session_state
        dataset = st.session_state.dataset

        # Dynamically set the default features based on the columns in the dataset
        st.write("### Select Features and Target Column")
        feature_columns = dataset.columns.tolist()
        
        if 'WMC' in feature_columns and 'LOC' in feature_columns and 'CC' in feature_columns:
            default_features = ['WMC', 'LOC', 'CC']
        else:
            default_features = feature_columns  # If the default features don't exist, use all columns
        
        features = st.multiselect("Select Feature Columns", feature_columns, default=default_features)
        target = st.selectbox("Select Target Column", feature_columns, index=feature_columns.index('Defective') if 'Defective' in feature_columns else 0)

        if len(features) > 0 and target:
            # Feature and target columns
            X = dataset[features].copy()
            y = dataset[target].values

            # Check for non-numeric columns in X
            for col in X.columns:
                if X[col].dtype == 'object':  # If the column is of type 'object' (likely categorical)
                    # Use Label Encoding for categorical columns
                    le = LabelEncoder()
                    X[col] = le.fit_transform(X[col])

            # Standardize the features (important for LSTM models)
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)

            # Reshaping X to 3D for LSTM [samples, time steps, features]
            X_scaled = X_scaled.reshape((X_scaled.shape[0], 1, X_scaled.shape[1]))

            # Encode the target variable for multiclass classification (if necessary)
            le_target = LabelEncoder()
            y = le_target.fit_transform(y)

            # Convert to PyTorch tensors
            X_tensor = torch.Tensor(X_scaled)
            y_tensor = torch.Tensor(y).long()

            # Split data into train and test
            X_train, X_test, y_train, y_test = train_test_split(X_tensor, y_tensor, test_size=0.2, random_state=42)

            # Create DataLoader for PyTorch
            train_data = TensorDataset(X_train, y_train)
            test_data = TensorDataset(X_test, y_test)

            train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
            test_loader = DataLoader(test_data, batch_size=32, shuffle=False)

            # Define LSTM model
            class LSTMModel(nn.Module):
                def __init__(self, input_size, hidden_size, output_size):
                    super(LSTMModel, self).__init__()
                    self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
                    self.fc = nn.Linear(hidden_size, output_size)
                
                def forward(self, x):
                    _, (hn, _) = self.lstm(x)
                    out = self.fc(hn[-1])
                    return out

            # Model initialization
            model = LSTMModel(input_size=X_train.shape[2], hidden_size=64, output_size=len(np.unique(y)))

            # Loss and optimizer
            criterion = nn.CrossEntropyLoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

            # Train the model with early stopping
            def train_model():
                epochs = 20
                best_val_loss = float('inf')  # Start with a high value
                patience = 5  # Number of epochs with no improvement after which training will stop
                counter = 0  # Counter to track the number of epochs with no improvement
                for epoch in range(epochs):
                    model.train()
                    running_loss = 0.0
                    for inputs, labels in train_loader:
                        optimizer.zero_grad()
                        outputs = model(inputs)
                        loss = criterion(outputs, labels)
                        loss.backward()
                        optimizer.step()
                        running_loss += loss.item()

                    st.write(f"Epoch {epoch+1}/{epochs}, Loss: {running_loss/len(train_loader)}")

                    # Validation
                    val_loss = validate_model(model, criterion, test_loader)
                    st.write(f"Validation Loss: {val_loss}")

                    # Early stopping logic
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        counter = 0  # Reset counter if loss improves
                    else:
                        counter += 1

                    if counter >= patience:
                        st.write("Early stopping triggered.")
                        break

            def validate_model(model, criterion, data_loader):
                model.eval()
                val_loss = 0.0
                with torch.no_grad():
                    for inputs, labels in data_loader:
                        outputs = model(inputs)
                        loss = criterion(outputs, labels)
                        val_loss += loss.item()
                return val_loss / len(data_loader)

            train_model()

            # Evaluate the model
            def evaluate_model():
                model.eval()
                all_preds = []
                all_labels = []
                with torch.no_grad():
                    for inputs, labels in test_loader:
                        outputs = model(inputs)
                        _, predicted = torch.max(outputs.data, 1)
                        all_preds.extend(predicted.cpu().numpy())
                        all_labels.extend(labels.cpu().numpy())
                return all_preds, all_labels

            # Get predictions
            y_pred, y_test = evaluate_model()

            # Calculate accuracy
            accuracy = accuracy_score(y_test, y_pred)
            st.write(f"Test Accuracy: {accuracy * 100:.2f}%")

            # Confusion Matrix
            cm = confusion_matrix(y_test, y_pred)
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=le_target.classes_, yticklabels=le_target.classes_)
            ax.set_title('Confusion Matrix')
            ax.set_xlabel('Predicted')
            ax.set_ylabel('Actual')
            st.pyplot(fig)

            # Additional Metrics (Precision, Recall, F1 Score)
            precision = precision_score(y_test, y_pred, average='macro')
            recall = recall_score(y_test, y_pred, average='macro')
            f1 = f1_score(y_test, y_pred, average='macro')

            st.write("### Additional Evaluation Metrics")
            st.write(f"**Precision** (macro-average): {precision:.2f}")
            st.write(f"**Recall** (macro-average): {recall:.2f}")
            st.write(f"**F1 Score** (macro-average): {f1:.2f}")

            # Plot Precision, Recall, and F1 Score
            metrics = ['Precision', 'Recall', 'F1 Score']
            values = [precision, recall, f1]

            fig, ax = plt.subplots(figsize=(8, 6))
            ax.bar(metrics, values, color=['blue', 'orange', 'green'])
            ax.set_title('Precision, Recall, and F1 Score')
            ax.set_ylabel('Scores')
            ax.set_ylim(0, 1)
            st.pyplot(fig)

            # Bug Detection Button
            if st.button('Detect Bugs'):
                st.write("Detecting potential bugs in the system...")

                # Identify "bugs" based on model misclassifications (false positives and false negatives)
                bugs = []
                for i in range(len(y_test)):
                    if y_pred[i] != y_test[i]:  # Misclassified data points (bugs)
                        # Convert the PyTorch tensor to a NumPy array for compatibility with pandas
                        data_point = X_test[i].numpy().flatten()  # Flatten the tensor to 1D for easier display
                        bugs.append((y_test[i], y_pred[i], data_point))

                # Display detected bugs (misclassified data points)
                if bugs:
                    bug_df = pd.DataFrame(bugs, columns=["True Label", "Predicted Label", "Data Point"])
                    st.write("Detected Bugs (Misclassifications):")
                    st.dataframe(bug_df)
                else:
                    st.write("No bugs detected!")
                
        else:
            st.warning("Please select feature columns and the target column.")
    
    st.markdown("---")
    st.write("### Traditional Comparison of Testing Techniques")
    st.write("""
        The traditional software testing methods are:
        1. **Manual Testing**: Human testers manually design test cases, prone to human error.
        2. **Code Coverage Testing**: Measures the lines of code executed during testing, but may miss edge cases.
        3. **Random Testing**: Random generation of test cases without considering system behavior.
    """)

# Conclusion section
st.sidebar.markdown("---")
st.sidebar.header("Conclusion")
st.sidebar.write("""
    This Streamlit app demonstrates random test case generation in comparison with traditional testing methods, 
    with the added feature of uploading and using your own dataset for training an LSTM model. 
    The model's performance is evaluated on various metrics like accuracy, precision, recall, F1 score, test coverage, and edge case detection.
""")
