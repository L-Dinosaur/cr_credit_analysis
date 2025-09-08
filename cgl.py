import pandas as pd
import numpy as np


class CGLSim:
    def __init__(self, _path):
        self.df = pd.read_excel(_path, sheet_name='Raw_Data')

        # processing data - melt

        self.df = self.df.melt(id_vars=['periods_on_book', 'repline'], var_name='vintage', value_name='cumulative_loss')

    def vintage_mean(self):
        """
        Calculates mean CGL across product line and period on book, per vintage, to identify difference between vintages
        :return: mean CGL per vintage
        """
        df_mean = self.df.pivot(columns=['vintage', 'periods_on_book'], index='repline', values='cumulative_loss')
        return df_mean

    def get_mdr(self):
        df_mdr = self.df.pivot(columns=['vintage', 'repline'], index='periods_on_book', values='cumulative_loss')
        df_mdr = np.maximum(df_mdr.loc[:, ~df_mdr.isna().all(axis=0)].fillna(method='bfill').diff(1), 0) # not sure why CGL went down for some vintages, to avoid modelling issue force to zero

        return df_mdr

if __name__ == '__main__':
    cgl = CGLSim('data/CGL_Data.xlsx')
    df = cgl.get_mdr()