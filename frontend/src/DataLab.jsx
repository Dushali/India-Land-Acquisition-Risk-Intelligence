
import { useEffect, useState } from 'react'
import API from './api'
import {
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer,
PieChart, Pie, Cell, ScatterChart, Scatter, CartesianGrid, Legend, LabelList
} from 'recharts'
import {
  Database, AlertCircle, Layers, Activity, RefreshCw
} from 'lucide-react'

const COLORS = ['#10b981', '#f59e0b', '#ef4444']

function StatCard({ title, value, icon: Icon, subtitle }) {
  return (
    <div className="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm">
      <div className="flex justify-between items-start">
        <div>
          <p className="text-sm text-slate-500">{title}</p>
          <h2 className="text-2xl font-bold text-slate-800 mt-2">{value}</h2>
          <p className="text-xs text-slate-400 mt-1">{subtitle}</p>
        </div>
        <div className="bg-indigo-50 p-3 rounded-xl">
          <Icon size={22} className="text-indigo-600" />
        </div>
      </div>
    </div>
  )
}

export default function DataLab() {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    API.get('/data-lab')
      .then(res => setData(res.data))
      .catch(() => setError('Failed to load Data Lab. Check backend server.'))
      .finally(() => setLoading(false))
  }, [])

  if (loading) {
    return (
      <div className="flex items-center justify-center p-20">
        <RefreshCw className="animate-spin text-indigo-600" />
        <span className="ml-3 text-slate-500">Loading Data Lab...</span>
      </div>
    )
  }

  if (error) {
    return <div className="p-6 text-red-600">{error}</div>
  }

  const classData = Object.entries(data.class_distribution).map(([name, value]) => ({
    name, value
  }))

  const missingData = Object.entries(data.missing_values).map(([name, value]) => ({
    name, value
  }))

  const outlierData = Object.entries(data.outliers)
    .map(([name, value]) => ({ name, value }))
    .sort((a, b) => b.value - a.value)

  const stats = data.statistics

  return (
    <div className="space-y-6">

      <div>
        <h1 className="text-2xl font-bold text-slate-800">Data Lab</h1>
        <p className="text-slate-500 mt-1">
          Data exploration, preprocessing analysis, feature engineering and dimensionality reduction.
        </p>
      </div>

      {/* Dataset Overview */}
      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
        <StatCard
          title="Total Records"
          value={data.overview.rows.toLocaleString()}
          icon={Database}
          subtitle="Dataset observations"
        />
        <StatCard
          title="Total Features"
          value={data.overview.columns}
          icon={Layers}
          subtitle="Dataset columns"
        />
        <StatCard
          title="Duplicate Rows"
          value={data.overview.duplicate_rows}
          icon={AlertCircle}
          subtitle="Repeated records"
        />
        <StatCard
          title="PCA Components"
          value={data.pca.components}
          icon={Activity}
          subtitle={`${(data.pca.total_variance * 100).toFixed(1)}% variance captured`}
        />
      </div>

      {/* Missing Values */}
      <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm">
        <h2 className="font-semibold text-slate-800 text-lg mb-4">
          Missing Value Analysis
        </h2>

        <div className="h-72">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={missingData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="name" angle={-30} textAnchor="end" height={80} interval={0} fontSize={11} />
              <YAxis />
              <Tooltip />
              <Bar dataKey="value" fill="#6366f1" radius={[5, 5, 0, 0]}>
  <LabelList dataKey="value" position="top" />
</Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>

        <p className="text-sm text-slate-500 mt-2">
          Missing values are counted for every column. Zero indicates no missing values.
        </p>
      </div>

      {/* Outlier Analysis */}
      <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm">
        <h2 className="font-semibold text-slate-800 text-lg mb-4">
          Outlier Analysis (IQR Method)
        </h2>

        <div className="h-80">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={outlierData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="name" angle={-30} textAnchor="end" height={80} interval={0} fontSize={11} />
              <YAxis />
              <Tooltip />
              <Bar dataKey="value" fill="#f59e0b" radius={[5, 5, 0, 0]}>
  <LabelList dataKey="value" position="top" />
</Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Class Distribution */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">

        <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm">
          <h2 className="font-semibold text-slate-800 text-lg mb-4">
            Risk Class Distribution
          </h2>

          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={classData}
                  dataKey="value"
                  nameKey="name"
                  cx="50%"
                  cy="50%"
                  outerRadius={100}
                  label={({ name, percent }) =>
                    `${name} ${(percent * 100).toFixed(1)}%`
                  }
                >
                  {classData.map((entry, index) => (
                    <Cell key={entry.name} fill={COLORS[index % COLORS.length]} />
                  ))}
                </Pie>
                <Tooltip />
                <Legend />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Statistical Summary */}
        <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm overflow-x-auto">
          <h2 className="font-semibold text-slate-800 text-lg mb-4">
            Statistical Summary
          </h2>

          <table className="min-w-full text-sm">
            <thead>
              <tr className="bg-slate-50 text-slate-600">
                <th className="p-3 text-left">Feature</th>
                <th className="p-3 text-right">Mean</th>
                <th className="p-3 text-right">Std</th>
                <th className="p-3 text-right">Min</th>
                <th className="p-3 text-right">Max</th>
              </tr>
            </thead>

            <tbody>
              {Object.entries(stats).map(([feature, values]) => (
                <tr key={feature} className="border-t border-slate-100">
                  <td className="p-3 font-medium text-slate-700">{feature}</td>
                  <td className="p-3 text-right">{values.mean?.toFixed(2)}</td>
                  <td className="p-3 text-right">{values.std?.toFixed(2)}</td>
                  <td className="p-3 text-right">{values.min?.toFixed(2)}</td>
                  <td className="p-3 text-right">{values.max?.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Feature Engineering */}
      <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm">
        <h2 className="font-semibold text-slate-800 text-lg mb-2">
          Feature Engineering
        </h2>

        <p className="text-sm text-slate-500 mb-4">
          New features are derived from existing columns to represent normalized
          relationships between objections, litigation and affected villages.
        </p>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {data.feature_engineering.new_features.map(feature => (
            <div key={feature} className="p-4 rounded-xl bg-indigo-50 border border-indigo-100">
              <p className="font-medium text-indigo-700">{feature}</p>
              <p className="text-xs text-indigo-500 mt-1">
                Derived feature
              </p>
            </div>
          ))}
        </div>

        <div className="overflow-x-auto mt-5">
          <table className="min-w-full text-sm">
            <thead>
              <tr className="bg-slate-50">
                {data.feature_engineering.sample.length > 0 &&
                  Object.keys(data.feature_engineering.sample[0]).map(key => (
                    <th key={key} className="p-3 text-left text-slate-600">{key}</th>
                  ))}
              </tr>
            </thead>

            <tbody>
              {data.feature_engineering.sample.map((row, index) => (
                <tr key={index} className="border-t border-slate-100">
                  {Object.values(row).map((value, i) => (
                    <td key={i} className="p-3 text-slate-700">{value}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* PCA */}
      <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm">
        <h2 className="font-semibold text-slate-800 text-lg mb-2">
          PCA — Dimensionality Reduction
        </h2>

        <p className="text-sm text-slate-500 mb-4">
          Principal Component Analysis transforms six numerical features into
          two components for visualization.
        </p>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mb-5">
          <div className="bg-slate-50 p-4 rounded-xl">
            <p className="text-sm text-slate-500">PC1 Variance</p>
            <h3 className="text-xl font-bold text-slate-800">
              {(data.pca.explained_variance[0] * 100).toFixed(2)}%
            </h3>
          </div>

          <div className="bg-slate-50 p-4 rounded-xl">
            <p className="text-sm text-slate-500">PC2 Variance</p>
            <h3 className="text-xl font-bold text-slate-800">
              {(data.pca.explained_variance[1] * 100).toFixed(2)}%
            </h3>
          </div>

          <div className="bg-slate-50 p-4 rounded-xl">
            <p className="text-sm text-slate-500">Total Variance</p>
            <h3 className="text-xl font-bold text-slate-800">
              {(data.pca.total_variance * 100).toFixed(2)}%
            </h3>
          </div>
        </div>

        <div className="h-96">
          <ResponsiveContainer width="100%" height="100%">
            <ScatterChart>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="PC1" type="number" name="PC1" />
              <YAxis dataKey="PC2" type="number" name="PC2" />
              <Tooltip cursor={{ strokeDasharray: '3 3' }} />
              <Legend />

              {['Low', 'Medium', 'High'].map((risk, index) => (
                <Scatter
                  key={risk}
                  name={risk}
                  data={data.pca.points.filter(point => point.risk === risk)}
                  fill={COLORS[index]}
                  opacity={0.65}
                />
              ))}
            </ScatterChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Disclaimer */}
      <div className="bg-amber-50 border border-amber-200 rounded-xl p-4">
        <p className="text-sm text-amber-800">
          <strong>Research Disclaimer:</strong> {data.disclaimer}
          {' '}Outliers are identified statistically and are not automatically removed.
          PCA and feature engineering shown here are exploratory analyses.
        </p>
      </div>

    </div>
  )
}
