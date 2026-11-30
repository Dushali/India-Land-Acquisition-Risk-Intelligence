
import { useEffect, useState } from 'react'
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, Legend, Area, ReferenceLine
} from 'recharts'
import {
  Activity, TrendingUp, RefreshCw, BrainCircuit,
  CalendarRange, AlertTriangle
} from 'lucide-react'

const API_URL = 'https://land-acquisition-risk-intelligence-india.onrender.com/api/time-series'
export default function TimeSeriesLab() {

  const [data, setData] = useState(null)
  const [horizon, setHorizon] = useState(12)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const fetchData = async (selectedHorizon = horizon) => {

    setLoading(true)
    setError('')

    try {

      const response = await fetch(
        `${API_URL}?horizon=${selectedHorizon}`
      )

      const result = await response.json()

      if (!response.ok) {
        throw new Error(result.error || 'Failed to load time series data')
      }

      setData(result)

    } catch (err) {

      setError(err.message || 'Unable to connect to backend')

    } finally {

      setLoading(false)

    }
  }

  useEffect(() => {
    fetchData(horizon)
  }, [horizon])

  if (loading && !data) {
    return (
      <div className="min-h-[400px] flex items-center justify-center">
        <div className="text-center">
          <RefreshCw className="animate-spin mx-auto mb-4 text-blue-500" size={32} />
          <p className="text-gray-500">
            Training ARIMA and SARIMA models...
          </p>
        </div>
      </div>
    )
  }

  if (error && !data) {
    return (
      <div className="p-6 rounded-2xl border border-red-200 bg-red-50 dark:bg-red-950/20">
        <p className="text-red-500 font-semibold">{error}</p>
        <button
          onClick={() => fetchData(horizon)}
          className="mt-4 px-4 py-2 rounded-xl bg-blue-600 text-white"
        >
          Retry
        </button>
      </div>
    )
  }

  if (!data) return null

  const arimaForecast = data.forecasts.ARIMA || []
  const sarimaForecast = data.forecasts.SARIMA || []

  const futureDates = arimaForecast.map(item => item.date)

  const chartData = [
    ...data.historical.map(item => ({
      date: item.date,
      historical: item.delay
    })),
    ...futureDates.map(date => {

      const arima = arimaForecast.find(item => item.date === date)
      const sarima = sarimaForecast.find(item => item.date === date)

      return {
        date,
        arima: arima?.forecast,
        arimaLower: arima?.lower,
        arimaUpper: arima?.upper,
        sarima: sarima?.forecast,
        sarimaLower: sarima?.lower,
        sarimaUpper: sarima?.upper
      }
    })
  ]

  const arimaMetrics = data.evaluation.find(
    item => item.model === 'ARIMA'
  )

  const sarimaMetrics = data.evaluation.find(
    item => item.model === 'SARIMA'
  )

  const bestModel = arimaMetrics && sarimaMetrics
    ? arimaMetrics.rmse <= sarimaMetrics.rmse
      ? 'ARIMA'
      : 'SARIMA'
    : 'N/A'

  const avgForecast = (forecast) =>
    forecast.length
      ? (
          forecast.reduce((sum, item) => sum + item.forecast, 0)
          / forecast.length
        ).toFixed(2)
      : 'N/A'

  const lastHistorical = data.historical[
    data.historical.length - 1
  ]

  return (

    <div className="space-y-6">

      {/* Header */}

      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">

        <div>
          <h1 className="text-2xl font-bold text-gray-900 dark:text-white">
            Time Series Forecasting Lab
          </h1>

          <p className="text-gray-500 mt-1">
            Monthly procedural delay forecasting using ARIMA and SARIMA
          </p>
        </div>

        <button
          onClick={() => fetchData(horizon)}
          disabled={loading}
          className="flex items-center gap-2 px-4 py-2 rounded-xl bg-blue-600 text-white hover:bg-blue-700 disabled:opacity-50"
        >
          <RefreshCw size={16} className={loading ? 'animate-spin' : ''} />
          Refresh Models
        </button>

      </div>

      {/* Horizon selector */}

      <div className="p-5 rounded-2xl border border-gray-200 dark:border-gray-700 bg-white dark:bg-gray-900">

        <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">

          <div className="flex items-center gap-3">
            <CalendarRange className="text-blue-500" size={22} />

            <div>
              <p className="font-semibold text-gray-800 dark:text-white">
                Forecast Horizon
              </p>

              <p className="text-sm text-gray-500">
                Select the number of future months
              </p>
            </div>
          </div>

          <div className="flex gap-2">

            {[3, 6, 12].map(month => (

              <button
                key={month}
                onClick={() => setHorizon(month)}
                className={`px-5 py-2 rounded-xl font-medium transition ${
                  horizon === month
                    ? 'bg-blue-600 text-white'
                    : 'bg-gray-100 dark:bg-gray-800 text-gray-600 dark:text-gray-300'
                }`}
              >
                {month} Months
              </button>

            ))}

          </div>

        </div>

      </div>

      {/* KPI Cards */}

      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">

        <div className="p-5 rounded-2xl bg-white dark:bg-gray-900 border border-gray-200 dark:border-gray-700">

          <div className="flex justify-between items-center">
            <p className="text-sm text-gray-500">Data Points</p>
            <Activity className="text-blue-500" size={20} />
          </div>

          <h2 className="text-3xl font-bold mt-3 text-gray-900 dark:text-white">
            {data.series_length}
          </h2>

          <p className="text-sm text-gray-500 mt-2">
            Monthly simulated observations
          </p>

        </div>

        <div className="p-5 rounded-2xl bg-white dark:bg-gray-900 border border-gray-200 dark:border-gray-700">

          <div className="flex justify-between items-center">
            <p className="text-sm text-gray-500">Forecast Period</p>
            <CalendarRange className="text-purple-500" size={20} />
          </div>

          <h2 className="text-3xl font-bold mt-3 text-gray-900 dark:text-white">
            {horizon} Months
          </h2>

          <p className="text-sm text-gray-500 mt-2">
            Future predictions
          </p>

        </div>

        <div className="p-5 rounded-2xl bg-white dark:bg-gray-900 border border-gray-200 dark:border-gray-700">

          <div className="flex justify-between items-center">
            <p className="text-sm text-gray-500">Best Model</p>
            <BrainCircuit className="text-green-500" size={20} />
          </div>

          <h2 className="text-3xl font-bold mt-3 text-gray-900 dark:text-white">
            {bestModel}
          </h2>

          <p className="text-sm text-gray-500 mt-2">
            Based on holdout RMSE
          </p>

        </div>

        <div className="p-5 rounded-2xl bg-white dark:bg-gray-900 border border-gray-200 dark:border-gray-700">

          <div className="flex justify-between items-center">
            <p className="text-sm text-gray-500">Last Observation</p>
            <TrendingUp className="text-orange-500" size={20} />
          </div>

          <h2 className="text-3xl font-bold mt-3 text-gray-900 dark:text-white">
            {lastHistorical?.delay ?? 'N/A'}
          </h2>

          <p className="text-sm text-gray-500 mt-2">
            Procedural delay (days)
          </p>

        </div>

      </div>

      
      {/* Main Forecast Chart */}

      <div className="p-5 rounded-2xl border border-gray-200 dark:border-slate-700 bg-white dark:bg-slate-900">

        <div className="mb-5">
          <h2 className="text-lg font-bold text-slate-900 dark:text-white">
            Historical Trend & Forecast
          </h2>

          <p className="text-sm text-slate-600 dark:text-slate-400 mt-1">
            Historical observations and predicted procedural delays
          </p>
        </div>

        <div className="w-full h-[420px]">

          <ResponsiveContainer width="100%" height="100%">

            <LineChart
              data={chartData}
              margin={{ top: 20, right: 25, left: 15, bottom: 10 }}
            >

              <CartesianGrid
                stroke="#64748b"
                strokeOpacity={0.18}
                strokeDasharray="4 4"
              />

              <XAxis
                dataKey="date"
                tick={{ fill: '#94a3b8', fontSize: 11 }}
                axisLine={{ stroke: '#64748b' }}
                tickLine={{ stroke: '#64748b' }}
              />

              <YAxis
                tick={{ fill: '#94a3b8', fontSize: 12 }}
                axisLine={{ stroke: '#64748b' }}
                tickLine={{ stroke: '#64748b' }}
                label={{
                  value: 'Delay (days)',
                  angle: -90,
                  position: 'insideLeft',
                  fill: '#94a3b8'
                }}
              />

              <Tooltip
                contentStyle={{
                  backgroundColor: '#0f172a',
                  border: '1px solid #475569',
                  borderRadius: '12px',
                  color: '#f8fafc',
                  padding: '12px'
                }}
                labelStyle={{
                  color: '#f8fafc',
                  fontWeight: 600,
                  marginBottom: '8px'
                }}
                itemStyle={{
                  color: '#e2e8f0'
                }}
                cursor={{
                  stroke: '#94a3b8',
                  strokeDasharray: '4 4'
                }}
              />

              <Legend
                wrapperStyle={{
                  paddingTop: '15px',
                  color: '#cbd5e1'
                }}
              />

              <ReferenceLine
                x={lastHistorical?.date}
                stroke="#f59e0b"
                strokeDasharray="5 5"
                label={{
                  value: 'Forecast begins',
                  fill: '#f59e0b',
                  fontSize: 12
                }}
              />

              <Line
                type="monotone"
                dataKey="historical"
                name="Historical"
                stroke="#94a3b8"
                strokeWidth={3}
                dot={false}
                connectNulls={false}
              />

              <Line
                type="monotone"
                dataKey="arima"
                name="ARIMA Forecast"
                stroke="#60a5fa"
                strokeWidth={3}
                dot={{ r: 4, fill: '#60a5fa' }}
                activeDot={{ r: 7 }}
                connectNulls={false}
              />

              <Line
                type="monotone"
                dataKey="sarima"
                name="SARIMA Forecast"
                stroke="#34d399"
                strokeWidth={3}
                dot={{ r: 4, fill: '#34d399' }}
                activeDot={{ r: 7 }}
                connectNulls={false}
              />

              <Line
                type="monotone"
                dataKey="arimaLower"
                name="ARIMA Lower Bound"
                stroke="#60a5fa"
                strokeOpacity={0.55}
                strokeDasharray="5 5"
                strokeWidth={1.5}
                dot={false}
                connectNulls={false}
              />

              <Line
                type="monotone"
                dataKey="arimaUpper"
                name="ARIMA Upper Bound"
                stroke="#60a5fa"
                strokeOpacity={0.55}
                strokeDasharray="5 5"
                strokeWidth={1.5}
                dot={false}
                connectNulls={false}
              />

              <Line
                type="monotone"
                dataKey="sarimaLower"
                name="SARIMA Lower Bound"
                stroke="#34d399"
                strokeOpacity={0.55}
                strokeDasharray="5 5"
                strokeWidth={1.5}
                dot={false}
                connectNulls={false}
              />

              <Line
                type="monotone"
                dataKey="sarimaUpper"
                name="SARIMA Upper Bound"
                stroke="#34d399"
                strokeOpacity={0.55}
                strokeDasharray="5 5"
                strokeWidth={1.5}
                dot={false}
                connectNulls={false}
              />

            </LineChart>

          </ResponsiveContainer>

        </div>

      </div>

      {/* Evaluation */}

      <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">

        {[ 
          { name: 'ARIMA', metrics: arimaMetrics, color: 'blue' },
          { name: 'SARIMA', metrics: sarimaMetrics, color: 'green' }
        ].map(model => (

          <div
            key={model.name}
            className="p-5 rounded-2xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900"
          >

            <h2 className="text-lg font-bold text-gray-900 dark:text-white">
              {model.name} Evaluation
            </h2>

            <p className="text-sm text-gray-500 mt-1">
              Holdout test evaluation (12 months)
            </p>

            <div className="grid grid-cols-2 gap-4 mt-5">

              <div className="p-4 rounded-xl bg-slate-100 dark:bg-slate-800">
                <p className="text-sm font-medium text-slate-600 dark:text-slate-300">MAE</p>

                <h3 className="text-2xl font-bold mt-2 text-gray-900 dark:text-white">
                  {model.metrics?.mae ?? 'N/A'}
                </h3>

                <p className="text-xs text-gray-500 mt-1">
                  Mean Absolute Error
                </p>
              </div>

              <div className="p-4 rounded-xl bg-gray-100 dark:bg-gray-800">
                <p className="text-sm font-medium text-slate-600 dark:text-slate-300">RMSE</p>

                <h3 className="text-2xl font-bold mt-2 text-gray-900 dark:text-white">
                  {model.metrics?.rmse ?? 'N/A'}
                </h3>

                <p className="text-xs text-gray-500 mt-1">
                  Root Mean Squared Error
                </p>
              </div>

            </div>

          </div>

        ))}

      </div>

      {/* Average Forecast */}

      <div className="grid grid-cols-1 md:grid-cols-2 gap-5">

        <div className="p-5 rounded-2xl border border-blue-200 dark:border-blue-900 bg-blue-50 dark:bg-blue-950/20">

          <h3 className="font-semibold text-blue-700 dark:text-blue-400">
            ARIMA Average Forecast
          </h3>

          <h2 className="text-3xl font-bold mt-3 text-gray-900 dark:text-white">
            {avgForecast(arimaForecast)} days
          </h2>

          <p className="text-sm text-gray-500 mt-2">
            Average predicted delay across the selected horizon
          </p>

        </div>

        <div className="p-5 rounded-2xl border border-green-200 dark:border-green-900 bg-green-50 dark:bg-green-950/20">

          <h3 className="font-semibold text-green-700 dark:text-green-400">
            SARIMA Average Forecast
          </h3>

          <h2 className="text-3xl font-bold mt-3 text-gray-900 dark:text-white">
            {avgForecast(sarimaForecast)} days
          </h2>

          <p className="text-sm text-gray-500 mt-2">
            Average predicted delay across the selected horizon
          </p>

        </div>

      </div>

      {/* Forecast Table */}

      <div className="p-5 rounded-2xl border border-gray-200 dark:border-gray-700 bg-white dark:bg-gray-900">

        <h2 className="text-lg font-bold text-gray-900 dark:text-white mb-4">
          Forecast Details
        </h2>

        <div className="overflow-x-auto">

          <table className="w-full text-sm text-left">

            <thead className="text-slate-600 dark:text-slate-300 border-b border-slate-200 dark:border-slate-700">
              <tr>
                <th className="py-3 px-3">Month</th>
                <th className="py-3 px-3">ARIMA</th>
                <th className="py-3 px-3">ARIMA Range</th>
                <th className="py-3 px-3">SARIMA</th>
                <th className="py-3 px-3">SARIMA Range</th>
              </tr>
            </thead>

            <tbody>

              {futureDates.map(date => {

                const a = arimaForecast.find(item => item.date === date)
                const s = sarimaForecast.find(item => item.date === date)

                return (
                  <tr
                    key={date}
                    className="border-b border-slate-200 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800/70 transition"
                  >

                    <td className="py-3 px-3 font-medium text-gray-900 dark:text-white">
                      {date}
                    </td>

                    <td className="py-3 px-3 text-blue-500 font-semibold">
                      {a?.forecast}
                    </td>

                    <td className="py-3 px-3 text-slate-700 dark:text-slate-300">
  {a?.lower} – {a?.upper}
</td>

                    <td className="py-3 px-3 text-green-500 font-semibold">
                      {s?.forecast}
                    </td>

                    <td className="py-3 px-3 text-slate-700 dark:text-slate-300">
  {s?.lower} – {s?.upper}
</td>

                  </tr>
                )

              })}

            </tbody>

          </table>

        </div>

      </div>

      {/* Holdout Actual */}

      <div className="p-5 rounded-2xl border border-gray-200 dark:border-gray-700 bg-white dark:bg-gray-900">

        <h2 className="text-lg font-bold text-gray-900 dark:text-white mb-4">
          Holdout Actual Data
        </h2>

        <div className="overflow-x-auto">

          <table className="w-full text-sm text-left">

           <thead className="text-slate-600 dark:text-slate-300 border-b border-slate-200 dark:border-slate-700">
              <tr>
                <th className="py-3 px-3">Month</th>
                <th className="py-3 px-3">Actual Delay</th>
              </tr>
            </thead>

            <tbody>

              {data.holdout_actual.map(item => (
                <tr
                  key={item.date}
                  className="border-b border-slate-200 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800/70 transition"
                >
                  <td className="py-3 px-3 text-gray-900 dark:text-white">
                    {item.date}
                  </td>

                  <td className="py-3 px-3 font-semibold dark:text-white">
                    {item.actual} days
                  </td>
                </tr>
              ))}

            </tbody>

          </table>

        </div>

      </div>

      {/* Disclaimer */}

      <div className="p-4 rounded-xl border border-amber-200 dark:border-amber-900 bg-amber-50 dark:bg-amber-950/20 flex gap-3">

        <AlertTriangle className="text-amber-500 shrink-0 mt-1" size={20} />

        <p className="text-sm text-amber-800 dark:text-amber-300">
          {data.disclaimer}
        </p>

      </div>

      {error && (
        <p className="text-sm text-red-500">{error}</p>
      )}

    </div>
  )
}
