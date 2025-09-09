import pandas as pd
import numpy as np


class LoanDataAnalytics:
    def __init__(self, _path):
        self.data_path = _path
        self.df = pd.read_csv(self.data_path)

        # preprocessing
        self._convert_date('origination_on')
        self._convert_date('charged_off_on')
        self._convert_date('reporting_date')
        self.df.replace({'DQ 90-119': 'DQ 60+', 'DQ 60-89': 'DQ 60+'})

    def _convert_date(self, date_col):
        self.df[date_col] = pd.to_datetime(self.df[date_col], origin='1899-12-30', unit='D')

    def cumulative_gross_loss(self):
        """
        Calculating loan level cumulative gross loss expressed as a ratio of the origination amount
        Assumption 1: gross loss - recoveries not included in the gross loss calculation
        Assumption 2: origination amount using the gross principal balance which includes fees
        :return: timeseries per loan of cumulative gross loss rate
        """
        df_cgl = self.df[['loan_id', 'reporting_date', 'initial_principal_balance', 'gross_co_this_period']].copy()
        df_cgl['cumulative_gross_loss'] = df_cgl.groupby('loan_id')['gross_co_this_period'].cumsum() / df_cgl['initial_principal_balance']
        return df_cgl[['loan_id', 'reporting_date', 'cumulative_gross_loss']]

    def cumulative_gross_loss_total(self):
        """
        Calculating portfolio level cumulative gross loss expressed as a ratio of the origination amount
        Assumption 1: gross loss - recoveries not included in the gross loss calculation
        Assumption 2: origination amount using the gross principal balance which includes fees
        :return: timeseries of cumulative gross loss rate
        """
        df_cgl = self.df[['reporting_date', 'initial_principal_balance', 'gross_co_this_period']].copy()
        df_cgl = df_cgl.groupby('reporting_date').sum()
        df_cgl['cumulative_gross_loss'] = df_cgl['gross_co_this_period'].cumsum() / df_cgl['initial_principal_balance']
        return df_cgl[['reporting_date', 'cumulative_gross_loss']]

    def conditional_prepayment_rate(self):
        """
        Calculating annualized unscheduled payment expressed as a ratio of periodic remaining balance
        :return: timeseries per loan of conditional prepayment rate
        """
        df_cpr = self.df[['loan_id', 'reporting_date', 'unpaid_principal_balance', 'prepayments_this_period']].copy()

        df_cpr['periodic_remaining_balance'] = df_cpr['unpaid_principal_balance'] + df_cpr['prepayments_this_period']
        df_cpr['conditional_prepayment_rate_un_ann'] = df_cpr['prepayments_this_period'] / df_cpr['periodic_remaining_balance']

        df_cpr['conditional_prepayment_rate'] = np.maximum(1 - (1 - df_cpr['conditional_prepayment_rate_un_ann'].fillna(0)) ** 12, 0)
        return df_cpr[['loan_id', 'reporting_date', 'conditional_prepayment_rate']]

    def conditional_prepayment_rate_total(self):
        """
        Calculating annualized unscheduled payment expressed as a ratio of periodic remaining balance
        :return: timeseries of conditional prepayment rate
        """
        df_cpr = self.df[['reporting_date', 'unpaid_principal_balance', 'prepayments_this_period']].copy()

        df_cpr['periodic_remaining_balance'] = df_cpr['unpaid_principal_balance'] + df_cpr['prepayments_this_period']

        df_cpr = df_cpr.groupby('reporting_date').sum()

        df_cpr['conditional_prepayment_rate_un_ann'] = df_cpr['prepayments_this_period'] / df_cpr['periodic_remaining_balance']

        df_cpr['conditional_prepayment_rate'] = np.maximum(1 - (1 - df_cpr['conditional_prepayment_rate_un_ann'].fillna(0)) ** 12, 0)
        return df_cpr[['conditional_prepayment_rate']]

    def conditional_default_rate(self):
        """
        Calculating annualized periodic loss expressed as a ratio of periodic beginning balance
        :return: timeseries per loan of conditional default rate
        """
        df_cdr = self.df[['loan_id', 'reporting_date', 'unpaid_principal_balance', 'total_principal_this_period', 'gross_co_this_period', 'prepayments_this_period']].copy()
        df_cdr['periodic_loss_un_ann'] = df_cdr['gross_co_this_period'] / (df_cdr['unpaid_principal_balance'] + df_cdr['total_principal_this_period'] + df_cdr['gross_co_this_period'] - df_cdr['prepayments_this_period'])
        df_cdr['conditional_default_rate'] = 1- (1 - df_cdr['periodic_loss_un_ann'].fillna(0)) ** 12
        return df_cdr[['loan_id', 'reporting_date', 'conditional_default_rate']]

    def conditional_default_rate_total(self):
        """
        Calculating annualized periodic loss expressed as a ratio of periodic beginning balance
        :return: timeseries of conditional default rate
        """
        df_cdr = self.df[['reporting_date', 'unpaid_principal_balance', 'total_principal_this_period', 'gross_co_this_period', 'prepayments_this_period']].copy()
        df_cdr = df_cdr.groupby('reporting_date').sum()
        df_cdr['periodic_loss_un_ann'] = df_cdr['gross_co_this_period'] / (df_cdr['unpaid_principal_balance'] + df_cdr['total_principal_this_period'] + df_cdr['gross_co_this_period'] - df_cdr['prepayments_this_period'])
        df_cdr['conditional_default_rate'] = 1- (1 - df_cdr['periodic_loss_un_ann'].fillna(0)) ** 12
        return df_cdr[['conditional_default_rate']]

    def recovery_rate(self):
        """
        Calculating cumulative recovery expressed as a ratio of charge-off amount
        :return: timeseries per loan of recovery rate
        """
        df_rr = self.df[['loan_id', 'reporting_date', 'gross_co_this_period', 'recoveries_this_period']].copy()
        df_rr['recovery_rate'] = df_rr.groupby('loan_id')['recoveries_this_period'].cumsum() / df_rr.groupby('loan_id')['gross_co_this_period'].cumsum()
        return df_rr[['loan_id', 'reporting_date', 'recovery_rate']].fillna(0)

    def recovery_rate_total(self):
        """
        Calculating cumulative recovery expressed as a ratio of charge-off amount
        :return: timeseries of recovery rate
        """
        df_rr = self.df[['reporting_date', 'gross_co_this_period', 'recoveries_this_period']].copy()
        df_rr = df_rr.groupby('reporting_date').sum()
        df_rr['recovery_rate'] = df_rr['recoveries_this_period'].cumsum() / df_rr['gross_co_this_period'].cumsum()
        return df_rr[['recovery_rate']].fillna(0)

    def weighted_average_credit_score(self):
        """
        Calculating weighted average credit score of the portfolio
        Assumption1: using periodic remaining balance as loan amount
        Assumption2: charged-off and prepaid loans don't count
        :return: timeseries of WACS
        """
        df_wacs = self.df[['loan_id', 'reporting_date', 'credit_score', 'unpaid_principal_balance']].copy()
        df_wacs['credit_score_by_balance'] = df_wacs['credit_score'] * df_wacs['unpaid_principal_balance']
        df_wacs = df_wacs[['reporting_date', 'credit_score_by_balance', 'unpaid_principal_balance']].groupby('reporting_date').sum()
        df_wacs['weighted_average_credit_score'] = df_wacs['credit_score_by_balance'] / df_wacs['unpaid_principal_balance']
        return df_wacs.reset_index()[['reporting_date', 'weighted_average_credit_score']]

    def weighted_average_coupon(self):
        """
        Calculating weighted average coupon of the portfolio
        Assumption1: using periodic remaining balance as loan amount
        Assumption2: charged-off and prepaid loans don't count
        Assumption3: coupon payment already incorporate weight of each loan, so this is a simple division
        :return: timeseries of WAC
        """
        df_wac = self.df[['reporting_date', 'scheduled_payment_amount', 'unpaid_principal_balance']].copy()
        df_wac = df_wac.groupby('reporting_date').sum()
        df_wac['weighted_average_coupon'] = df_wac['scheduled_payment_amount'] / df_wac['unpaid_principal_balance']
        return df_wac.reset_index()[['reporting_date', 'weighted_average_coupon']]

    def delinquency_bucket(self):
        """
        Calculating loan balance in delinquency buckets
        :return: timeseries per bucket of delinquency balance
        """
        df_db = self.df[['reporting_date', 'unpaid_principal_balance', 'gross_co_this_period', 'delinquency_bucket']].copy()
        df_db['unpaid_principal_balance'] = df_db['unpaid_principal_balance'] + df_db['gross_co_this_period'] # Account for charged off balance
        df_db = df_db[['reporting_date', 'unpaid_principal_balance', 'delinquency_bucket']].groupby(['reporting_date', 'delinquency_bucket']).sum().reset_index()
        df_db = df_db.pivot(index='reporting_date', columns='delinquency_bucket', values='unpaid_principal_balance').fillna(0)
        df_db['Charged Off'] = df_db['Charged Off'].cumsum()
        df_db.drop(columns=['Paid Off'], inplace=True)
        return df_db.reset_index()

    def output(self, out_path):
        """
        Writes dataframe to excel file in output path, one dataframe per sheet
        :return: None
        """
        pass


if __name__ == '__main__':
    lda = LoanDataAnalytics('data/loan_tape_-_vF.csv')
    df = lda.recovery_rate_total()
    print(df)
