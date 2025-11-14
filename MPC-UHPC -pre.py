import sys
import pandas as pd
from PyQt5.QtWidgets import (QApplication, QWidget, QVBoxLayout, QLabel, QLineEdit, QPushButton,
                             QTextEdit, QHBoxLayout, QMessageBox, QGridLayout, QFileDialog,
                             QGroupBox, QFrame, QSizePolicy)
import numpy as np
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.linear_model import BayesianRidge
from PyQt5.QtGui import QFont, QPalette, QColor
from PyQt5.QtCore import Qt, QObject, QThread, pyqtSignal
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error
from scipy.special import softmax
import traceback

# Base models configuration
base_models_config = {
    'RF': RandomForestRegressor(max_features=8, min_impurity_decrease=0, n_estimators=1032, min_samples_leaf=1,
                                min_samples_split=2, random_state=42),
    'XGB': XGBRegressor(colsample_bytree=8.25211391e-01, gamma=7.17164540e-01, learning_rate=1.71367442e-01,
                        max_depth=18, min_child_weight=3, reg_alpha=0.18, reg_lambda=0.42,
                        n_estimators=972, subsample=0.71, random_state=42),
    'CBR': CatBoostRegressor(depth=9, iterations=1674, learning_rate=1.50190546e-01, min_data_in_leaf=26,
                             reg_lambda=0.57,
                             subsample=8.13888838e-01, random_state=42, verbose=0),
    'LBM': LGBMRegressor(colsample_bytree=9.46924783e-01, learning_rate=1.13523746e-01,
                         max_depth=9, min_split_gain=0.08,
                         min_child_samples=16, n_estimators=1982, num_leaves=59, reg_alpha=0.36,
                         reg_lambda=9.65681794e-02,
                         subsample=9.93244705e-01, random_state=42, verbose=-1)
}

# Load default dataset
try:
    default_data = pd.read_csv("path.csv")
except Exception as e:
    print(f"Warning: Unable to load default data. {e}")
    default_data = None


# Training worker thread
class TrainingWorker(QObject):
    finished = pyqtSignal(dict, object, np.ndarray)
    error = pyqtSignal(str)
    progress = pyqtSignal(str)

    def __init__(self, data, base_models_config):
        super().__init__()
        self.data = data
        self.base_models_config = base_models_config

    def run(self):
        try:
            self.progress.emit("Starting training... Preparing data...")

            if self.data.shape[1] < 16:
                raise ValueError(
                    f"Data file must contain at least 16 columns (14 features + 1 target variable + 1 group_id). Your data has only {self.data.shape[1]} columns.")

            X = self.data.iloc[:, :14].values
            Y = self.data.iloc[:, 14].values
            groups = self.data.iloc[:, 15].values

            n_samples = X.shape[0]
            n_models = len(self.base_models_config)

            oof_preds = np.zeros((n_samples, n_models))
            all_fold_weights = []

            gkf = GroupKFold(n_splits=5)
            self.progress.emit("Executing 5-fold GroupKFold...")

            for fold, (train_idx, val_idx) in enumerate(gkf.split(X, Y, groups)):
                self.progress.emit(f"  Processing Fold {fold + 1}/5...")
                X_train_fold, Y_train_fold = X[train_idx], Y[train_idx]
                X_val_fold, Y_val_fold = X[val_idx], Y[val_idx]

                fold_alphas = []
                fold_oof_for_this_fold = np.zeros((len(val_idx), n_models))

                model_idx = 0
                for model_name, model in self.base_models_config.items():
                    model.fit(X_train_fold, Y_train_fold)

                    y_pred_val = model.predict(X_val_fold)

                    epsilon_m_k = mean_squared_error(Y_val_fold, y_pred_val)
                    delta = 1e-9
                    alpha_m_k = 1.0 / (epsilon_m_k + delta)

                    fold_alphas.append(alpha_m_k)
                    fold_oof_for_this_fold[:, model_idx] = y_pred_val
                    model_idx += 1

                w_m_k = softmax(fold_alphas)
                all_fold_weights.append(w_m_k)

                weighted_oof = np.sum(fold_oof_for_this_fold * w_m_k, axis=1)
                oof_preds[val_idx, 0] = weighted_oof

            ymeta_train = oof_preds[:, 0].reshape(-1, 1)

            avg_weights = np.mean(all_fold_weights, axis=0)
            final_aw_weights = avg_weights / np.sum(avg_weights)

            self.progress.emit("Training meta-model (BayesianRidge)...")
            meta_model = BayesianRidge()
            meta_model.fit(ymeta_train, Y)

            self.progress.emit("Retraining base models on all data...")
            trained_base_models = {}
            for model_name, model in self.base_models_config.items():
                model.fit(X, Y)
                trained_base_models[model_name] = model

            self.progress.emit("Training completed!")

            self.finished.emit(trained_base_models, meta_model, final_aw_weights)

        except Exception as e:
            detailed_error = traceback.format_exc()
            self.error.emit(f'Training error: {e}\n\n{detailed_error}')


# Custom styled group box
class StyledGroupBox(QGroupBox):
    def __init__(self, title, parent=None):
        super().__init__(title, parent)
        self.setStyleSheet("""
            QGroupBox {
                background-color: white;
                border: 2px solid #3498db;
                border-radius: 10px;
                margin-top: 1ex;
                padding-top: 15px;
                font-weight: bold;
                color: #2980b9;
                font-family: "Times New Roman";
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top left;
                padding: 0 5px;
                background-color: white;
                font-family: "Times New Roman";
            }
        """)


class PredictionApp(QWidget):
    def __init__(self, main_menu_app=None):
        super().__init__()
        self.main_menu_app = main_menu_app
        self.is_trained = False
        self.trained_base_models = {}
        self.trained_meta_model = None
        self.aw_weights = None
        self.base_models_config = base_models_config
        self.uploaded_data = None

        self.initUI()
        self.init_training_thread()

    def init_training_thread(self):
        self.thread = QThread()
        self.worker = None

    def initUI(self):
        # Set window title and size
        self.setWindowTitle('MPC-UHPC Mechanical Properties Prediction')
        self.setGeometry(100, 100, 900, 800)

        # Set overall background to white
        self.setStyleSheet("""
            background-color: white;
            font-family: "Times New Roman";
        """)

        # Main vertical layout
        main_layout = QVBoxLayout(self)
        main_layout.setSpacing(15)
        main_layout.setContentsMargins(20, 20, 20, 20)

        # Title label
        title_label = QLabel("MPC-UHPC Mechanical Properties Prediction")
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet("""
            QLabel {
                font-size: 20px;
                font-weight: bold;
                color: black;
                padding: 10px;
                border-bottom: 2px solid #3498db;
                font-family: "Times New Roman";
            }
        """)
        main_layout.addWidget(title_label)

        # ======================= Mixing Proportions Section =======================
        mixing_group = StyledGroupBox("Mixing Proportions")
        mixing_layout = QVBoxLayout()
        mixing_group.setLayout(mixing_layout)
        self.custom_labels = [
            "Temperature (°C)", "Phosphate Type", "M/P", "W/C", "Water Type", "B/M (%)",
            "S/B", "LBM/DBM (%)", "FA (%)", "SF (%)", "Vf (%)", "L/D", "Mold Type", "Curing Age (h)"
        ]
        grid_layout = QGridLayout()
        grid_layout.setHorizontalSpacing(15)
        grid_layout.setVerticalSpacing(10)
        grid_layout.setContentsMargins(15, 15, 15, 15)
        self.input_labels = [QLabel(label, self) for label in self.custom_labels]
        self.input_texts = [QLineEdit(self) for _ in range(len(self.custom_labels))]
        for row, (label, text_box) in enumerate(zip(self.input_labels, self.input_texts)):
            label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            label.setStyleSheet("""
                QLabel { color: #2c3e50; font-family: "Times New Roman"; font-weight: bold; font-size: 16px; }
            """)
            text_box.setMinimumHeight(30)
            text_box.setStyleSheet("""
                QLineEdit { padding: 5px; border: 1px solid #bdc3c7; border-radius: 4px; background-color: #f8f9fa; font-family: "Times New Roman"; font-size: 15px; }
                QLineEdit:focus { border: 2px solid #3498db; }
            """)
            grid_layout.addWidget(label, row, 0)
            grid_layout.addWidget(text_box, row, 1)
        mixing_layout.addLayout(grid_layout)
        main_layout.addWidget(mixing_group)

        # ======================= Training Data Selection Section =======================
        data_group = StyledGroupBox("Select Training Data")
        data_layout = QHBoxLayout()
        data_group.setLayout(data_layout)
        self.default_data_button = QPushButton("Use Default Data for Model Prediction")
        self.default_data_button.setStyleSheet("""
            QPushButton { background-color: #3498db; color: white; border: none; border-radius: 5px; padding: 10px 15px; font-weight: bold; font-family: "Times New Roman"; font-size: 18px; }
            QPushButton:hover { background-color: #2980b9; }
        """)
        self.default_data_button.clicked.connect(self.use_default_data)
        self.upload_data_button = QPushButton("Upload Custom Data for Model Training and Prediction")
        self.upload_data_button.setStyleSheet("""
            QPushButton { background-color: #2ecc71; color: white; border: none; border-radius: 5px; padding: 10px 15px; font-weight: bold; font-family: "Times New Roman"; font-size: 18px; }
            QPushButton:hover { background-color: #27ae60; }
        """)
        self.upload_data_button.clicked.connect(self.upload_data)
        data_layout.addWidget(self.default_data_button)
        data_layout.addWidget(self.upload_data_button)
        main_layout.addWidget(data_group)

        # ======================= Model Selection Section =======================
        model_group = StyledGroupBox("Prediction Model Selection")
        model_layout = QVBoxLayout()
        model_layout.setContentsMargins(15, 25, 15, 15)
        model_group.setLayout(model_layout)

        button_layout = QHBoxLayout()
        button_layout.setSpacing(15)
        self.model_buttons = []
        model_colors = {
            'RF': '#6A5ACD', 'XGB': '#228B22', 'CB': '#FF69B4', 'LGB': '#FFA500', 'Stacking': '#c0392b'
        }

        all_model_names = list(self.base_models_config.keys()) + ['Stacking']

        for model_name in all_model_names:
            button = QPushButton(model_name)
            button.setStyleSheet(f"""
                QPushButton {{
                    background-color: {model_colors.get(model_name, '#3498db')};
                    color: white; border: none; border-radius: 5px;
                    padding: 10px 15px; font-weight: bold; min-width: 100px;
                    font-family: "Times New Roman"; font-size: 16px;
                }}
                QPushButton:hover {{
                    background-color: {self.darken_color(model_colors.get(model_name, '#2980b9'))};
                }}
            """)
            button.clicked.connect(lambda _, mn=model_name: self.predict(mn))
            button_layout.addWidget(button)
            self.model_buttons.append(button)

        model_layout.addLayout(button_layout)
        main_layout.addWidget(model_group)

        # ======================= Training Button =======================
        self.train_button = QPushButton("Model Training")
        self.train_button.setStyleSheet("""
            QPushButton {
                background-color: #696969; color: white; border: none; border-radius: 15px;
                padding: 20px 40px; font-weight: bold; font-size: 20px;
                font-family: "Times New Roman";
            }
            QPushButton:hover { background-color: #5a5a5a; }
        """)
        self.train_button.clicked.connect(self.start_training)
        self.train_button.setFixedWidth(400)
        train_button_layout = QHBoxLayout()
        train_button_layout.addStretch(1)
        train_button_layout.addWidget(self.train_button)
        train_button_layout.addStretch(1)
        main_layout.addLayout(train_button_layout)

        # ======================= Prediction Result Section =======================
        result_group = StyledGroupBox("Prediction Result")
        result_layout = QVBoxLayout()
        result_group.setLayout(result_layout)
        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)
        self.result_text.setStyleSheet("""
            QTextEdit {
                border: 1px solid #bdc3c7; border-radius: 5px; padding: 15px;
                background-color: #f8f9fa; font-size: 16px; min-height: 50px;
                font-family: "Times New Roman";
            }
        """)
        result_layout.addWidget(self.result_text)
        main_layout.addWidget(result_group)

        # ======================= Bottom Button =======================
        bottom_layout = QHBoxLayout()
        bottom_layout.addStretch(1)
        self.back_button = QPushButton('Back')
        self.back_button.setStyleSheet("""
            QPushButton {
                background-color: #7f8c8d; color: white; border: none; border-radius: 5px;
                padding: 10px 25px; font-weight: bold;
                font-family: "Times New Roman"; font-size: 16px;
            }
            QPushButton:hover { background-color: #34495e; }
        """)
        self.back_button.clicked.connect(self.go_back)
        bottom_layout.addWidget(self.back_button)
        main_layout.addLayout(bottom_layout)

        # Initial state
        self.disable_prediction_buttons()
        self.setLayout(main_layout)

    def darken_color(self, hex_color, factor=0.8):
        color = QColor(hex_color)
        return color.darker(int(100 / factor)).name()

    def use_default_data(self):
        if default_data is not None:
            self.uploaded_data = default_data
            self.result_text.append("Using default data for model prediction.")
            self.train_button.setEnabled(True)
        else:
            QMessageBox.warning(self, 'Error', 'Default data failed to load.', QMessageBox.StandardButton.Ok)

    def upload_data(self):
        options = QFileDialog.Options()
        file_name, _ = QFileDialog.getOpenFileName(
            self, "Select Data File", "",
            "CSV Files (*.csv);;All Files (*)", options=options
        )
        if file_name:
            try:
                self.uploaded_data = pd.read_csv(file_name)
                self.result_text.append(f"Successfully loaded file: {file_name}")
                self.train_button.setEnabled(True)
            except Exception as e:
                QMessageBox.warning(self, 'Error', f'Unable to read file: {e}', QMessageBox.StandardButton.Ok)
                self.uploaded_data = None
        else:
            self.uploaded_data = None
            self.result_text.append("No file selected.")

    def start_training(self):
        if self.uploaded_data is None:
            QMessageBox.warning(self, 'Error', 'Please select a data source first.', QMessageBox.StandardButton.Ok)
            return

        self.train_button.setEnabled(False)
        self.train_button.setText("Training in progress... (Please wait)")
        self.disable_prediction_buttons()
        self.result_text.append("=" * 30)
        self.result_text.append("Starting model training... This may take a few minutes.")

        if self.thread.isRunning():
            self.thread.quit()
            self.thread.wait()

        self.worker = TrainingWorker(self.uploaded_data, self.base_models_config)
        self.worker.moveToThread(self.thread)

        self.worker.finished.connect(self.on_training_finished)
        self.worker.error.connect(self.on_training_error)
        self.worker.progress.connect(self.on_training_progress)
        self.thread.started.connect(self.worker.run)

        self.thread.start()

    def on_training_progress(self, message):
        self.result_text.append(message)

    def on_training_finished(self, trained_base_models, meta_model, aw_weights):
        self.trained_base_models = trained_base_models
        self.trained_meta_model = meta_model
        self.aw_weights = aw_weights
        self.is_trained = True

        self.result_text.append("Model training successful!")
        self.train_button.setEnabled(True)
        self.train_button.setText("Model Training")
        self.enable_prediction_buttons()
        self.thread.quit()
        self.thread.wait()

    def on_training_error(self, error_message):
        self.result_text.append(f"Training failed: {error_message}")
        QMessageBox.warning(self, 'Training Error', error_message, QMessageBox.StandardButton.Ok)
        self.train_button.setEnabled(True)
        self.train_button.setText("Model Training")
        self.is_trained = False
        self.thread.quit()
        self.thread.wait()

    def disable_prediction_buttons(self):
        for button in self.model_buttons:
            button.setEnabled(False)

    def enable_prediction_buttons(self):
        for button in self.model_buttons:
            button.setEnabled(True)

    def go_back(self):
        self.hide()
        if self.main_menu_app:
            self.main_menu_app.show()

    def predict(self, model_name):
        if not self.is_trained:
            QMessageBox.warning(self, 'Error', 'Please train the model first.', QMessageBox.StandardButton.Ok)
            return

        try:
            input_values = []
            for i, text_box in enumerate(self.input_texts):
                text = text_box.text()
                if not text:
                    QMessageBox.warning(self, 'Input Error', f'Please enter a value for {self.custom_labels[i]}',
                                        QMessageBox.StandardButton.Ok)
                    return
                try:
                    input_values.append(float(text))
                except ValueError:
                    QMessageBox.warning(self, 'Input Error', f'Invalid number for {self.custom_labels[i]}: {text}',
                                        QMessageBox.StandardButton.Ok)
                    return

            input_array = np.array(input_values).reshape(1, -1)

            if model_name != 'Stacking':
                selected_model = self.trained_base_models[model_name]
                prediction = selected_model.predict(input_array)[0]

            else:
                self.result_text.append("Executing AW-Stacking prediction...")

                pre_results = []
                for model_key in self.base_models_config.keys():
                    model = self.trained_base_models[model_key]
                    pred = model.predict(input_array)[0]
                    pre_results.append(pred)

                pre_results_array = np.array(pre_results)

                ymeta_input = np.sum(pre_results_array * self.aw_weights)

                ymeta_input_reshaped = ymeta_input.reshape(1, -1)
                prediction = self.trained_meta_model.predict(ymeta_input_reshaped)[0]

                self.result_text.append(f"  Base model predictions (RF,XGB,CB,LBM): {np.round(pre_results_array, 2)}")
                self.result_text.append(f"  Applied weights: {np.round(self.aw_weights, 3)}")
                self.result_text.append(f"  Weighted meta-feature: {ymeta_input:.4f}")

            self.result_text.clear()
            self.result_text.append(f'<b>Prediction using {model_name}:</b>')
            self.result_text.append(f'<span style="font-size: 16px; color: #c0392b;">{prediction:.4f} MPa</span>')
            self.result_text.append(f'<i>Input values: {", ".join(map(str, input_values))}</i>')

        except Exception as e:
            detailed_error = traceback.format_exc()
            QMessageBox.warning(self, 'Prediction Error', f'Error during prediction: {e}\n\n{detailed_error}',
                                QMessageBox.StandardButton.Ok)


if __name__ == '__main__':
    app = QApplication(sys.argv)
    font = QFont("Times New Roman", 15)
    app.setFont(font)
    ex = PredictionApp()
    ex.show()
    sys.exit(app.exec())