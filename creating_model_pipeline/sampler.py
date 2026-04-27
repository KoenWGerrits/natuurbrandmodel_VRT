import logging
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler


class SmoteSampler:
    """
    Past SMOTE toe op de gebalanceerde trainingsset.

    SMOTE wordt toegepast op de geschaalde numerieke features (na StandardScaler),
    zodat de afstandsberekening correct werkt. De ongeschaalde x_train wordt
    daarna gereconstrueerd via inverse_transform en aangevuld met categorische
    kolommen (STN) uit de originele trainingsset.

    Wanneer SMOTE actief is, worden sample weights op 1.0 gezet — SMOTE
    compenseert al voor de onevenwichtigheid; beide tegelijk gebruiken is
    contraproductief.
    """

    def __init__(self, random_state: int = 42, k_neighbors: int = 5):
        self.smote = SMOTE(random_state=random_state, k_neighbors=k_neighbors)

    def resample(
        self,
        x_train_scaled: pd.DataFrame,
        x_train: pd.DataFrame,
        y_train: pd.Series,
        cat_features: list,
        scaler: StandardScaler,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Voer SMOTE oversampling uit op de trainingsset.

        Parameters
        ----------
        x_train_scaled  : geschaalde numerieke trainingsfeatures
        x_train         : ongeschaalde trainingsfeatures (inclusief categorisch)
        y_train         : doelvariabele voor de trainingsset
        cat_features    : lijst van categorische kolomnamen (bijv. ["STN"])
        scaler          : de gefitte StandardScaler voor inverse transform

        Returns
        -------
        x_res_scaled    : hersampled geschaalde features
        x_res_unscaled  : hersampled ongeschaalde features (incl. STN)
        y_res           : hersampled doelvariabele
        w_res           : uniforme sample weights (Series van 1.0)
        """
        numeric_cols = x_train_scaled.columns.tolist()

        n_voor = len(x_train_scaled)
        brand_voor = int(y_train.sum())

        x_res_arr, y_res_arr = self.smote.fit_resample(
            x_train_scaled[numeric_cols].values, y_train.values
        )

        n_na = len(x_res_arr)
        n_synthetisch = n_na - n_voor

        x_res_scaled = pd.DataFrame(x_res_arr, columns=numeric_cols)

        x_res_unscaled = pd.DataFrame(
            scaler.inverse_transform(x_res_arr), columns=numeric_cols
        )
        for cat in cat_features:
            if cat in x_train.columns:
                x_res_unscaled[cat] = x_train[cat].mode()[0]

        y_res = pd.Series(y_res_arr, name=y_train.name)
        w_res = pd.Series(np.ones(n_na))

        brand_na = int(y_res.sum())
        logging.info(
            f"[SMOTE] {n_voor} -> {n_na} samples "
            f"({n_synthetisch} synthetisch toegevoegd)"
        )
        logging.info(
            f"[SMOTE] Brandklasse: {brand_voor}/{n_voor} "
            f"({brand_voor/n_voor*100:.1f}%) -> {brand_na}/{n_na} "
            f"({brand_na/n_na*100:.1f}%)"
        )
        print(
            f"[SMOTE] {n_voor} -> {n_na} samples "
            f"({n_synthetisch} synthetisch toegevoegd)"
        )
        print(
            f"[SMOTE] Brandklasse: {brand_voor}/{n_voor} "
            f"({brand_voor/n_voor*100:.1f}%) -> {brand_na}/{n_na} "
            f"({brand_na/n_na*100:.1f}%)"
        )

        return x_res_scaled, x_res_unscaled, y_res, w_res
