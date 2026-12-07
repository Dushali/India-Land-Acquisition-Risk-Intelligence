
import { useState } from 'react'
import API from './api'
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer
} from 'recharts'
import {
  Upload, FileSpreadsheet, Download, RefreshCw,
  AlertTriangle, CheckCircle2, Database, Activity,
  ShieldAlert, ShieldCheck, Shield, Search
} from 'lucide-react'

const panel = 'bg-white border border-slate-200 rounded-2xl p-5 shadow-sm'

function MetricCard({ title, value, icon: Icon, color }) {
  return (
    <div className={panel}>
      <div className="flex items-center justify-between">
        <div>
          <p className="text-sm text-slate-500">{title}</p>
          <p className="text-2xl font-bold text-slate-800 mt-2">{value}</p>
        </div>
        <div className={`p-3 rounded-xl ${color}`}>
          <Icon size={21} />
        </div>
      </div>
    </div>
  )
}

export default function BatchAnalysis() {
  const [file, setFile] = useState(null)
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [filter, setFilter] = useState('All')
  const [search, setSearch] = useState('')

  const downloadTemplate = async () => {
    try {
      const response = await API.get('/batch-template', {
        responseType: 'blob'
      })

      const url = window.URL.createObjectURL(new Blob([response.data]))
      const link = document.createElement('a')
      link.href = url
      link.setAttribute('download', 'land_acquisition_batch_template.csv')
      document.body.appendChild(link)
      link.click()
      link.remove()
      window.URL.revokeObjectURL(url)
    } catch (err) {
      setError('Unable to download the CSV template.')
    }
  }

  const handleFile = (selectedFile) => {
    setError('')
    setData(null)

    if (!selectedFile) return

    if (!selectedFile.name.toLowerCase().endsWith('.csv')) {
      setError('Only CSV files are supported.')
      setFile(null)
      return
    }

    setFile(selectedFile)
  }

  const runAnalysis = async () => {
    if (!file) {
      setError('Please select a CSV file first.')
      return
    }

    setLoading(true)
    setError('')
    setData(null)

    try {
      const formData = new FormData()
      formData.append('file', file)

      const response = await API.post('/batch-analysis', formData)
      setData(response.data)
    } catch (err) {
      setError(
        err.response?.data?.error ||
        'Batch analysis failed. Please check your CSV and backend.'
      )
    } finally {
      setLoading(false)
    }
  }

  const downloadResults = () => {
    if (!data?.results) return

    const rows = data.results

    if (!rows.length) return

    const headers = Object.keys(rows[0])

    const escapeCSV = (value) => {
      if (value === null || value === undefined) return ''
      const text = String(value)
      return `"${text.replaceAll('"', '""')}"`
    }

    const csv = [
      headers.map(escapeCSV).join(','),
      ...rows.map(row => headers.map(h => escapeCSV(row[h])).join(','))
    ].join('\n')

    const blob = new Blob([csv], {
      type: 'text/csv;charset=utf-8;'
    })

    const url = window.URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = 'land_acquisition_batch_predictions.csv'
    document.body.appendChild(link)
    link.click()
    link.remove()
    window.URL.revokeObjectURL(url)
  }

  const summary = data?.summary || {}

const distribution = Object.entries(
  summary.risk_distribution || {}
).map(([risk_level, count]) => ({
  risk_level,
  count,
  percentage: summary.total_projects
    ? ((count / summary.total_projects) * 100).toFixed(1)
    : 0,
}))

  const filteredResults = (data?.results || []).filter(row => {
    const riskMatch =
      filter === 'All' || row.predicted_risk === filter

    const searchMatch = Object.values(row).some(value =>
      String(value ?? '').toLowerCase().includes(search.toLowerCase())
    )

    return riskMatch && searchMatch
  })

  const getRiskStyle = (risk) => {
    if (risk === 'High')
      return 'bg-red-100 text-red-700 border-red-200'

    if (risk === 'Medium')
      return 'bg-amber-100 text-amber-700 border-amber-200'

    return 'bg-emerald-100 text-emerald-700 border-emerald-200'
  }

  const getRiskIcon = (risk) => {
    if (risk === 'High') return ShieldAlert
    if (risk === 'Medium') return Shield
    return ShieldCheck
  }

  return (
    <div className="space-y-6">

      {/* Header */}
      <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <FileSpreadsheet className="text-blue-600" size={25} />
            <h1 className="text-2xl font-bold text-slate-800">
              Batch Analysis
            </h1>
          </div>
          <p className="text-slate-500 mt-2">
            Upload multiple land acquisition projects and generate bulk risk predictions.
          </p>
        </div>

        <button
          onClick={downloadTemplate}
          className="flex items-center gap-2 px-4 py-2.5 rounded-xl border border-slate-200 bg-white hover:bg-slate-50 text-slate-700"
        >
          <Download size={17} />
          Download CSV Template
        </button>
      </div>

      {/* Upload Section */}
      <div className={panel}>
        <div className="flex items-center gap-2 mb-4">
          <Upload className="text-blue-600" size={22} />
          <h2 className="text-lg font-semibold text-slate-800">
            Upload Project Dataset
          </h2>
        </div>

        <div className="border-2 border-dashed border-slate-300 hover:border-blue-400 rounded-2xl p-8 text-center transition">
          <FileSpreadsheet className="mx-auto text-blue-500" size={42} />

          <p className="font-semibold text-slate-700 mt-4">
            Select a CSV dataset
          </p>

          <p className="text-sm text-slate-500 mt-2">
            Upload project records containing all required model features.
          </p>

          <label className="inline-flex items-center gap-2 mt-5 bg-blue-600 hover:bg-blue-700 text-white px-5 py-2.5 rounded-xl cursor-pointer transition">
            <Upload size={17} />
            Choose CSV File

            <input
              type="file"
              accept=".csv"
              className="hidden"
              onChange={e => handleFile(e.target.files?.[0])}
            />
          </label>

          {file && (
            <div className="mt-5 bg-blue-50 border border-blue-100 rounded-xl p-4 inline-flex items-center gap-3">
              <FileSpreadsheet className="text-blue-600" size={20} />
              <div className="text-left">
                <p className="font-semibold text-blue-800">{file.name}</p>
                <p className="text-xs text-blue-600">
                  {(file.size / 1024).toFixed(2)} KB
                </p>
              </div>
            </div>
          )}
        </div>

        {error && (
          <div className="mt-4 bg-red-50 border border-red-200 text-red-700 p-4 rounded-xl flex gap-3">
            <AlertTriangle size={20} className="shrink-0" />
            <p className="text-sm">{error}</p>
          </div>
        )}

        <button
          disabled={!file || loading}
          onClick={runAnalysis}
          className="mt-5 w-full sm:w-auto flex items-center justify-center gap-2 bg-blue-600 hover:bg-blue-700 disabled:bg-slate-300 disabled:cursor-not-allowed text-white px-6 py-3 rounded-xl transition"
        >
          {loading ? (
            <>
              <RefreshCw className="animate-spin" size={18} />
              Analyzing Projects...
            </>
          ) : (
            <>
              <Activity size={18} />
              Run Batch Prediction
            </>
          )}
        </button>
      </div>

      {/* Results */}
      {data && (
        <>
          {/* KPI */}
          <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
            <MetricCard
              title="Total Projects"
              value={summary.total_projects ?? 0}
              icon={Database}
              color="bg-blue-100 text-blue-600"
            />

            <MetricCard
              title="High Risk Projects"
              value={distribution.find(d => d.risk_level === 'High')?.count ?? 0}
              icon={ShieldAlert}
              color="bg-red-100 text-red-600"
            />

            <MetricCard
              title="Medium Risk Projects"
              value={distribution.find(d => d.risk_level === 'Medium')?.count ?? 0}
              icon={Shield}
              color="bg-amber-100 text-amber-600"
            />

            <MetricCard
              title="Avg. Confidence"
              value={`${summary.average_confidence ?? 0}%`}
              icon={CheckCircle2}
              color="bg-emerald-100 text-emerald-600"
            />
          </div>

          {/* Distribution */}
          <div className={panel}>
            <h2 className="text-lg font-semibold text-slate-800">
              Risk Distribution
            </h2>
            <p className="text-sm text-slate-500 mt-1">
              Predicted risk categories across uploaded projects.
            </p>

            <div className="h-80 mt-5">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={distribution}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="risk_level" />
                  <YAxis />
                  <Tooltip />
                  <Bar dataKey="count" fill="#3b82f6" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mt-4">
              {distribution.map(item => {
                const Icon = getRiskIcon(item.risk_level)

                return (
                  <div
                    key={item.risk_level}
                    className={`rounded-xl border p-4 ${getRiskStyle(item.risk_level)}`}
                  >
                    <div className="flex justify-between items-center">
                      <div>
                        <p className="text-sm font-medium">
                          {item.risk_level} Risk
                        </p>
                        <p className="text-2xl font-bold mt-1">
                          {item.count}
                        </p>
                        <p className="text-xs mt-1">
                          {item.percentage}% of projects
                        </p>
                      </div>
                      <Icon size={26} />
                    </div>
                  </div>
                )
              })}
            </div>
          </div>

          {/* Table */}
          <div className={panel}>
            <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
              <div>
                <h2 className="text-lg font-semibold text-slate-800">
                  Project Prediction Results
                </h2>
                <p className="text-sm text-slate-500 mt-1">
                  Review, search and filter individual predictions.
                </p>
              </div>

              <button
                onClick={downloadResults}
                className="flex items-center gap-2 bg-emerald-600 hover:bg-emerald-700 text-white px-4 py-2.5 rounded-xl"
              >
                <Download size={17} />
                Export Results CSV
              </button>
            </div>

            <div className="flex flex-col sm:flex-row gap-3 mt-5">
              <div className="relative flex-1">
                <Search
                  className="absolute left-3 top-3 text-slate-400"
                  size={18}
                />
                <input
                  value={search}
                  onChange={e => setSearch(e.target.value)}
                  placeholder="Search project records..."
                  className="w-full border border-slate-200 rounded-xl pl-10 pr-4 py-2.5 text-sm text-slate-700 outline-none focus:ring-2 focus:ring-blue-200"
                />
              </div>

              <select
                value={filter}
                onChange={e => setFilter(e.target.value)}
                className="border border-slate-200 rounded-xl px-4 py-2.5 text-sm text-slate-700"
              >
                <option value="All">All Risk Levels</option>
                <option value="Low">Low Risk</option>
                <option value="Medium">Medium Risk</option>
                <option value="High">High Risk</option>
              </select>
            </div>

            <div className="overflow-x-auto mt-5">
              {filteredResults.length === 0 ? (
                <p className="text-center text-slate-500 py-10">
                  No matching projects.
                </p>
              ) : (
                <table className="w-full text-sm text-left min-w-[900px]">
                  <thead className="bg-slate-50 text-slate-600">
                    <tr>
                      <th className="p-3">#</th>
                      <th className="p-3">State</th>
                      <th className="p-3">District</th>
                      <th className="p-3">Project Type</th>
                      <th className="p-3">Stage</th>
                      <th className="p-3">Delay Days</th>
                      <th className="p-3">Risk</th>
                      <th className="p-3">Confidence</th>
                    </tr>
                  </thead>

                  <tbody>
                    {filteredResults.map((row, index) => (
                      <tr
                        key={index}
                        className="border-b border-slate-100 hover:bg-slate-50"
                      >
                        <td className="p-3 text-slate-500">{index + 1}</td>
                        <td className="p-3 text-slate-700">{row.state}</td>
                        <td className="p-3 text-slate-700">{row.district}</td>
                        <td className="p-3 text-slate-700">{row.project_type}</td>
                        <td className="p-3 text-slate-700">
                          {row.administrative_stage}
                        </td>
                        <td className="p-3 text-slate-700">
                          {row.predicted_delay_days != null
                            ? `${row.predicted_delay_days} days`
                          : 'N/A'}
                        </td>
                        <td className="p-3">
                          <span
                            className={`px-3 py-1 rounded-lg border text-xs font-semibold ${getRiskStyle(row.predicted_risk)}`}
                          >
                            {row.predicted_risk}
                          </span>
                        </td>
                        <td className="p-3 text-slate-700">
                          {row.prediction_confidence}%
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>

            <p className="text-xs text-slate-400 mt-4">
              Showing {filteredResults.length} of {data.results.length} records.
            </p>
          </div>

          {/* Disclaimer */}
          <div className="bg-amber-50 border border-amber-200 rounded-xl p-4">
            <p className="text-sm text-amber-800">
              <strong>Research disclaimer:</strong> {data.disclaimer}
            </p>
          </div>
        </>
      )}
    </div>
  )
}
