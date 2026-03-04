import pandas as pd
import numpy as np
from sklearn.linear_model import ElasticNetCV
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# It's best practice to load and prepare this once, outside the main script.
# sp500_constituents = pd.read_csv('ticket_field.csv')
# sp500_constituents['Date'] = pd.to_datetime(sp500_constituents['Date'])

def run_linear_backtest(df, sp500_constituents_df, y_var='RTN1M', train_months=6, test_months=1, embargo_months=1,  blackout_months = 1,
                        random_state=42, n_jobs=-1, l1_ratio=[.1, .5, .7, .9, .95, .99, 1], cv=5):
    """
    Run a walk-forward backtest using a regularized linear model (ElasticNetCV).
    
    Parameters:
    -----------
    df : pandas DataFrame
        DataFrame containing features and target variable.
    sp500_constituents_df : pandas DataFrame
        DataFrame with ['Date', 'Ticker'] of historical index constituents.
    y_var : str, default='RTN1M'
        Target variable to predict.
    train_months : int, default=6
        Total lookback period for each fold.
    test_months : int, default=1
        Number of months to use for testing.
    embargo_months : int, default=1
        Number of months to use as embargo period.
    blackout_months : int, default=1
        Data availability lag for features.
    random_state : int, default=42
        Random seed for reproducibility.
    n_jobs : int, default=-1
        Number of CPU cores to use for model training.
    l1_ratio : list or float, default=[.1, .5, .7, .9, .95, .99, 1]
        The list of L1 ratios to test in ElasticNetCV. 1.0 is a pure Lasso model.
    cv : int, default=5
        Number of cross-validation folds for ElasticNetCV to find the best alpha.

    Returns:
    --------
    dict
        Dictionary containing results dataframe and performance metrics.
    """
    df = df.copy()
    
    # --- SETUP (Same as your XGBoost function) ---
    exclude_cols = ['Date', 'Company', 'RTN1M', 'RTN3M', 'RTN6M', 'RTN1Y', 
                    'LOG1M', 'LOG3M', 'LOG6M', 'LOG1Y', 'GICS_Sector_news', 
                    'GICS_Sector_quant']
    x_vars = [col for col in df.columns if col not in exclude_cols and pd.api.types.is_numeric_dtype(df[col])]
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values(['Date', 'Company']).reset_index(drop=True)
    df[y_var] = pd.to_numeric(df[y_var], errors='coerce')

    # --- BLACKOUT (Same as your XGBoost function) ---
    print(f"Applying {blackout_months}-month data lag (blackout) to all {len(x_vars)} features...")
    x_lagged = df.groupby('Company')[x_vars].shift(blackout_months)
    non_x_cols = [col for col in df.columns if col not in x_vars]
    lagged_df = pd.concat([df[non_x_cols], x_lagged], axis=1)
    df = lagged_df 
    
    print("Filling x variable nans with 0...")
    df[x_vars] = df[x_vars].fillna(0)

    start_date = df['Date'].min()
    end_date = df['Date'].max()
    print(f"Data available from {start_date.date()} to {end_date.date()}")
    print(f"Using {len(x_vars)} x_vars")
    print("-" * 50)
  
    # --- WALK-FORWARD LOOP SETUP (Same as your XGBoost function) ---
    all_predictions = []
    period_ics = []
    feature_importances = []

    if train_months <= embargo_months:
        raise ValueError(f"Invalid Parameters: train_months ({train_months}) must be > embargo_months.")
    
    current_date = start_date

    while True:
        test_start = current_date + pd.DateOffset(months=train_months)
        test_end = test_start + pd.DateOffset(months=test_months)
        
        # We stop the entire backtest when the test_end date exceeds the last available date in the dataset
        if test_end > end_date: 
            break
        
        train_end = test_start - pd.DateOffset(months=embargo_months)
        train_start = current_date

        available_universe_dates = sp500_constituents_df[sp500_constituents_df['Date'] <= test_start]['Date']
        
        # SKIP CONDITION 2: No universe data available for this fold
        # We skip this fold if there are no S&P 500 constituent snapshots available on or before test_start
        # This typically occurs at the very beginning of the backtest if constituent data starts later than feature data
        if available_universe_dates.empty:
            current_date += pd.DateOffset(months=test_months)
            continue
        universe_date = available_universe_dates.max()
        fold_universe = sp500_constituents_df[sp500_constituents_df['Date'] == universe_date]['Ticker'].unique().tolist()
        df_filtered = df[df['Company'].isin(fold_universe)]
        
        print(f"Training: {train_start.date()} to {train_end.date()} | Testing: {test_start.date()} to {test_end.date()} | Universe from {universe_date.date()} ({len(fold_universe)} stocks)")
        
        train_df = df_filtered[(df_filtered['Date'] >= train_start) & (df_filtered['Date'] < train_end)].copy()
        test_df = df_filtered[(df_filtered['Date'] >= test_start) & (df_filtered['Date'] < test_end)].copy()
        
        train_df.dropna(subset=[y_var], inplace=True)
        test_df.dropna(subset=[y_var], inplace=True)
        
        # SKIP CONDITION 3: Train or test set is empty after removing missing target values
        # We skip this fold if either:
        #   a) Training set has no valid observations after dropping rows with NaN in the target variable (y_var)
        #   b) Test set has no valid observations after dropping rows with NaN in the target variable (y_var)
        # This can occur when:
        #   - The universe filtering removes all stocks (e.g., constituent list is empty for that period)
        #   - Data quality issues result in all targets being missing for a specific time period
        #   - There's insufficient data in the early or late periods of the dataset
        if train_df.empty or test_df.empty:
            print("  -> Skipping fold due to empty data after cleaning.")
            current_date += pd.DateOffset(months=test_months)
            continue

        X_train, y_train = train_df[x_vars], train_df[y_var]
        X_test, y_test = test_df[x_vars], test_df[y_var]
        
        ### --- START OF CRITICAL NEW MODELING BLOCK FOR LINEAR MODELS --- ###

        # 1. IMPUTATION: Sklearn linear models cannot handle NaNs. We must impute.
        imputer = SimpleImputer(strategy='median')
        X_train_imputed = imputer.fit_transform(X_train)
        X_test_imputed = imputer.transform(X_test) # Use imputer fitted on the train set

        # 2. SCALING: Linear models require scaled features.
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_imputed)
        X_test_scaled = scaler.transform(X_test_imputed) # Use scaler fitted on the train set
        
        # 3. MODEL TRAINING: Use ElasticNetCV. It finds the best regularization (alpha) automatically.
        model = ElasticNetCV(l1_ratio=l1_ratio, cv=cv, random_state=random_state, n_jobs=n_jobs)
        model.fit(X_train_scaled, y_train)

        # 4. FEATURE IMPORTANCE: For linear models, the coefficients are the importances.
        importance_df = pd.DataFrame({
            'feature': x_vars,
            'importance': model.coef_,
            'test_start': test_start
        })
        feature_importances.append(importance_df)

        # 5. PREDICTION: Use the imputed and scaled test set.
        predictions = model.predict(X_test_scaled)
        
        ### --- END OF CRITICAL NEW MODELING BLOCK --- ###
        
        fold_results = test_df[['Date', 'Company']].copy()
        fold_results['actual'] = y_test
        fold_results['predicted'] = predictions 
        
        period_ic = fold_results[['actual', 'predicted']].corr(method='spearman').iloc[0, 1]
        period_ics.append(period_ic)
        
        all_predictions.append(fold_results)
        current_date += pd.DateOffset(months=test_months)
    
    # --- ANALYSIS (Identical to your XGBoost function) ---
    print("-" * 50)
    
    if all_predictions:
        results_df = pd.concat(all_predictions, ignore_index=True)
        all_feature_importances = pd.concat(feature_importances, ignore_index=True)
        avg_feature_importance = all_feature_importances.groupby('feature')['importance'].agg(['mean', 'std', 'min', 'max']).reset_index()
        avg_feature_importance = avg_feature_importance.sort_values('mean', key=abs, ascending=False).reset_index(drop=True)

        actual = results_df['actual']
        predicted = results_df['predicted']
        
        mse = mean_squared_error(actual, predicted)
        ic = results_df[['actual', 'predicted']].corr(method='spearman').iloc[0, 1]
        r2 = r2_score(actual, predicted)
        mae = mean_absolute_error(actual, predicted)
        mask = actual != 0
        mape = np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100 if mask.any() else np.nan
        
        period_ics = np.array(period_ics)
        mean_ic = np.mean(period_ics)
        std_ic = np.std(period_ics, ddof=1)
        info_stability = mean_ic / std_ic if std_ic > 0 else np.nan
        std_returns = actual.std()
        mae_to_std_ratio = mae / std_returns if std_returns > 0 else np.nan
        
        print("LINEAR MODEL BACKTEST COMPLETE.")
        print(f"Total out-of-sample predictions: {len(results_df)}")
        print(f"Overall Mean Squared Error: {mse:.6f}")
        print(f"Overall Information Coefficient (IC): {ic:.4f}")
        print(f"Information Stability (higher is better): {info_stability:.4f}")
        print(f"Out-of-sample R^2: {r2:.4f}")
        print(f"Mean Absolute Error (MAE): {mae:.6f}")
        print(f"Mean Absolute Percentage Error (MAPE): {mape:.2f}%")
        print(f"Standard Deviation of Returns: {std_returns:.6f}")
        print(f"MAE/σ(returns) Ratio (lower is better): {mae_to_std_ratio:.4f}")
        
        print("\nTop 10 Most Important Features (Average Absolute Coefficient):")
        print(avg_feature_importance.head(10).to_string(index=False))
        
        return {
            'results_df': results_df, 'mse': mse, 'ic': ic, 'information stability': info_stability,
            'r2': r2, 'mae': mae, 'mape': mape, 'std_returns': std_returns, 'mae_to_std_ratio': mae_to_std_ratio,
            'period_ics': period_ics, 'number of periods': len(period_ics),
            'feature_importances_by_period': all_feature_importances, 'avg_feature_importance': avg_feature_importance     
        }
    else:
        print("Backtest did not produce any results.")
        return None
    




import pandas as pd
import numpy as np

def construct_equal_weighted_portfolio(top_stocks, market_data, initial_capital=1000000, top_n=100, verbose=False):
    """
    Constructs and tracks a realistic, compounding equal-weighted portfolio of top stocks.
    (Docstring remains the same)
    """
    # --- Data preparation (no changes needed here) ---
    market_data = market_data.rename(columns={'BF/B':'BF-B', 'BRK/B':'BRK-B'})
    if not pd.api.types.is_datetime64_any_dtype(top_stocks['Date']):
        top_stocks = top_stocks.copy()
        top_stocks['Date'] = pd.to_datetime(top_stocks['Date'])
    
    # Robustly handle if market_data has Date in index or 
    if 'Date' not in market_data.columns and pd.api.types.is_datetime64_any_dtype(market_data.index):
        market_data = market_data.reset_index()
    if not pd.api.types.is_datetime64_any_dtype(market_data['Date']):
        market_data = market_data.copy()
        market_data['Date'] = pd.to_datetime(market_data['Date'])

    def ew_portfolio(port, n=top_n):
        # Using .head() on a sorted DataFrame is more reliable for getting top N
        port_top_n = port.sort_values(by='Rank', ascending=True).head(min(n, len(port)))
        ew = 1 / len(port_top_n)
        port_top_n['Opti_Weight'] = ew
        return port_top_n

    portfolio_history = {}
    current_capital = initial_capital
    rebalance_dates = sorted(top_stocks['Date'].unique())
    
    # Process each rebalance date
    for i, date in enumerate(rebalance_dates):
        if verbose:
            print(f"Processing rebalance date: {date}")

        # Mark the previous portfolio to market to get the new capital base for this period
        if i > 0:
            prev_date = rebalance_dates[i-1]
            prev_portfolio_positions = portfolio_history[prev_date]['positions']
            current_prices = market_data[market_data['Date'] == date]
            
            if current_prices.empty: # If no prices for today, can't mark to market.
                # Carry forward previous capital. A more complex model might handle this differently.
                current_capital = portfolio_history[prev_date]['capital_base']
            else:
                new_portfolio_value = 0
                for position in prev_portfolio_positions:
                    company = position['Company']
                    shares = position['Shares']
                    if company in current_prices.columns:
                        current_price = current_prices[company].values[0]
                        if pd.notna(current_price) and current_price > 0:
                            new_portfolio_value += shares * current_price
                
                # Update the capital base with the marked-to-market value
                current_capital = new_portfolio_value
        
        # Store the starting capital for this period
        portfolio_history[date] = {'capital_base': current_capital, 'positions': [], 'total_value': 0, 'cash': current_capital}

        # Construct the new portfolio based on the updated capital
        port = top_stocks[top_stocks['Date'] == date].copy()
        port = ew_portfolio(port, n=top_n)
        
        date_prices = market_data[market_data['Date'] == date]
        if date_prices.empty or port.empty: continue

        portfolio = []
        for idx, row in port.iterrows():
            company = row['Company']
            weight = row['Opti_Weight']
            target_value = current_capital * weight
            
            if company in market_data.columns:
                price = date_prices[company].values[0]
                if pd.notna(price) and price > 0:
                    shares = target_value / price
                    portfolio.append({'Company': company, 'Weight': weight, 'Price': price, 'Shares': shares, 'Value': target_value})

        # Update portfolio history with the newly constructed positions
        total_value_invested = sum(p['Value'] for p in portfolio)
        cash_leftover = current_capital - total_value_invested
        portfolio_history[date]['positions'] = portfolio
        portfolio_history[date]['total_value'] = total_value_invested
        portfolio_history[date]['cash'] = cash_leftover

    # --- MODIFIED BLOCK TO ENSURE CONSISTENT OUTPUT ---

    performance_df = None
    if len(portfolio_history) > 1:
        dates = sorted(portfolio_history.keys())
        
        # Get the starting capital base for each period
        portfolio_values = [portfolio_history[d]['capital_base'] for d in dates]
        
        # Create a temporary DataFrame to calculate returns
        temp_df = pd.DataFrame({
            'Date': dates,
            'Portfolio_Value': portfolio_values
        })
        
        # The total cumulative return is the total growth from the initial capital
        temp_df['Cumulative_Return'] = (temp_df['Portfolio_Value'] / initial_capital) - 1
        
        # Select only the required columns to match the original output format
        performance_df = temp_df[['Date', 'Cumulative_Return']].copy()
        
        # We start tracking returns from the second period, so drop the first row
        performance_df = performance_df.iloc[1:].reset_index(drop=True)

    return {
        'portfolio_history': portfolio_history,
        'performance_df': performance_df
    }

def analyze_portfolio_performance(portfolio_results, risk_free_rate=0.035, plot=True):
    """
    Calculate and display comprehensive performance metrics for a portfolio.
    
    Parameters:
    -----------
    portfolio_results : dict
        Output from construct_equal_weighted_portfolio function, containing:
        - portfolio_history: Dict mapping dates to portfolio positions and values
        - performance_df: DataFrame with dates and cumulative returns
    risk_free_rate : float, optional
        Annual risk-free rate for Sharpe ratio calculation (default: 0.00)
    plot : bool, optional
        Whether to display a plot of cumulative returns (default: True)
    
    Returns:
    --------
    dict
        Dictionary of portfolio performance statistics
    DataFrame
        DataFrame with clean period returns
    """
    portfolio_history = portfolio_results.get('portfolio_history', {})
    performance_df = portfolio_results.get('performance_df')
    
    # Initialize stats dictionary
    portfolio_stats = {}
    
    if performance_df is None or len(performance_df) < 2:
        print("Insufficient performance data to calculate metrics")
        return {}, None
    
    # Calculate clean period returns
    def calculate_clean_returns(perf_df):
        # Get raw data
        cum_returns = perf_df['Cumulative_Return'].values
        dates = perf_df['Date'].values
        
        # Calculate period-to-period returns properly
        period_returns = []
        period_dates = []
        
        for i in range(1, len(cum_returns)):
            # Simple return calculation: (new_value/old_value) - 1
            prev_value = 1 + cum_returns[i-1]  # Convert from return to value
            curr_value = 1 + cum_returns[i]
            
            # This handles identical consecutive values correctly (return = 0)
            period_return = (curr_value / prev_value) - 1
            
            period_returns.append(period_return)
            period_dates.append(dates[i])
            
        return np.array(period_returns), np.array(period_dates)

    # Calculate clean period returns
    monthly_returns, monthly_dates = calculate_clean_returns(performance_df)
    
    # Create DataFrame of clean returns for potential further analysis
    returns_df = pd.DataFrame({
        'Date': monthly_dates,
        'Return': monthly_returns
    })
    
    # Calculate performance metrics
    portfolio_stats['Total Return'] = f"{performance_df['Cumulative_Return'].iloc[-1]:.2%}"
    
    # Safe annualized return calculation
    if len(monthly_returns) > 0:
        # Adjust annualization factor based on data frequency (assuming monthly)
        periods_per_year = 12
        n_periods = len(monthly_returns)
        ann_return = ((1 + performance_df['Cumulative_Return'].iloc[-1]) ** (periods_per_year / n_periods) - 1)
        portfolio_stats['Annualized Return'] = f"{ann_return:.2%}"
        portfolio_stats['_ann_return_raw'] = ann_return  # Raw value for calculations
    else:
        portfolio_stats['Annualized Return'] = "N/A"
        portfolio_stats['_ann_return_raw'] = None
    
    # Risk metrics with safety checks
    if len(monthly_returns) > 0 and not np.all(monthly_returns == 0):
        # Filter out potential remaining inf values just to be safe
        clean_returns = monthly_returns[np.isfinite(monthly_returns)]
        
        monthly_vol = clean_returns.std()
        annual_vol = monthly_vol * np.sqrt(12)
        
        portfolio_stats['Volatility (Monthly)'] = f"{monthly_vol:.2%}"
        portfolio_stats['Volatility (Annual)'] = f"{annual_vol:.2%}"
        portfolio_stats['_annual_vol_raw'] = annual_vol  # Raw value for calculations
        
        # Safe Sharpe ratio calculation
        if monthly_vol > 0:
            monthly_rfr = (1 + risk_free_rate) ** (1/12) - 1  # Convert annual to monthly
            sharpe_ratio = (clean_returns.mean() - monthly_rfr) / monthly_vol * np.sqrt(12)
            portfolio_stats['Sharpe Ratio'] = f"{sharpe_ratio:.2f}"
        else:
            # Special case for zero volatility
            mean_return = clean_returns.mean()
            monthly_rfr = (1 + risk_free_rate) ** (1/12) - 1
            if mean_return > monthly_rfr:
                portfolio_stats['Sharpe Ratio'] = "∞ (positive excess return with no volatility)"
            elif mean_return < monthly_rfr:
                portfolio_stats['Sharpe Ratio'] = "-∞ (negative excess return with no volatility)"
            else:
                portfolio_stats['Sharpe Ratio'] = "0.00 (no excess return)"
    else:
        portfolio_stats['Volatility (Monthly)'] = "N/A"
        portfolio_stats['Volatility (Annual)'] = "N/A"
        portfolio_stats['_annual_vol_raw'] = None
        portfolio_stats['Sharpe Ratio'] = "N/A"
    
    # Maximum drawdown with safety checks
    cumulative = performance_df['Cumulative_Return'].values
    if len(cumulative) > 0:
        peak = np.maximum.accumulate(cumulative)
        # Avoid division by zero
        drawdown = np.zeros_like(cumulative)
        non_zero_peak = peak > 0
        if np.any(non_zero_peak):
            drawdown[non_zero_peak] = (cumulative[non_zero_peak] - peak[non_zero_peak]) / peak[non_zero_peak]
            max_drawdown = np.min(drawdown)
            portfolio_stats['Maximum Drawdown'] = f"{max_drawdown:.2%}"
            portfolio_stats['_max_drawdown_raw'] = max_drawdown  # Raw value for calculations
        else:
            portfolio_stats['Maximum Drawdown'] = "0.00%"
            portfolio_stats['_max_drawdown_raw'] = 0.0
    else:
        portfolio_stats['Maximum Drawdown'] = "N/A"
        portfolio_stats['_max_drawdown_raw'] = None
    
    # Portfolio composition metrics
    if portfolio_history:
        avg_positions = np.mean([len(details['positions']) for _, details in portfolio_history.items()])
        portfolio_stats['Average Portfolio Size'] = f"{avg_positions:.1f} positions"
        
        # Calculate turnover
        company_sets = [set(p['Company'] for p in details['positions']) 
                        for _, details in portfolio_history.items()]
        turnover_rates = []
        for i in range(1, len(company_sets)):
            prev_companies = company_sets[i-1]
            curr_companies = company_sets[i]
            companies_removed = len(prev_companies - curr_companies)
            turnover_rate = companies_removed / len(prev_companies) if prev_companies else 0
            turnover_rates.append(turnover_rate)
            
        if turnover_rates:
            avg_turnover = np.mean(turnover_rates)
            portfolio_stats['Average Turnover'] = f"{avg_turnover:.2%} per period"
            portfolio_stats['_avg_turnover_raw'] = avg_turnover  # Raw value for calculations
        else:
            portfolio_stats['Average Turnover'] = "N/A"
            portfolio_stats['_avg_turnover_raw'] = None
    else:
        portfolio_stats['Average Portfolio Size'] = "N/A"
        portfolio_stats['Average Turnover'] = "N/A"
        portfolio_stats['_avg_turnover_raw'] = None
    
    # Print results
    print("\n" + "="*50)
    print("PORTFOLIO PERFORMANCE STATISTICS")
    print("="*50)
    for stat, value in portfolio_stats.items():
        if not stat.startswith('_'):  # Don't print internal raw values
            print(f"{stat:20s}: {value}")
    print("="*50)
    
    # Plot cumulative returns if requested
    if plot and len(performance_df) > 0:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(18, 6))
        plt.plot(performance_df['Date'], performance_df['Cumulative_Return'] * 100)
        plt.title('Portfolio Cumulative Returns (%)')
        plt.xlabel('Date')
        plt.ylabel('Cumulative Returns (%)')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    # Remove internal raw values from returned dictionary
    clean_stats = {k: v for k, v in portfolio_stats.items() if not k.startswith('_')}
    
    return clean_stats, returns_df



# calculate the top 100 companies by the value of each factor, then sort them
def top_100_by_factor(merged_df: pd.DataFrame, factor: str) -> pd.DataFrame:
    df = merged_df.copy()
    df = df[['Date', 'Company', factor]].dropna(subset=[factor])
    df = df.sort_values(['Date', factor], ascending=[True, False])
    df['Rank'] = df.groupby('Date')[factor].rank(method='first', ascending=False)
    top_100 = df[df['Rank'] <= 100].copy()
    return top_100
