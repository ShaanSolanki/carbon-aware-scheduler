{{/* Standard Helm name helpers. */}}

{{- define "cas.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "cas.fullname" -}}
{{- if .Values.fullnameOverride -}}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" -}}
{{- else -}}
{{- $name := default .Chart.Name .Values.nameOverride -}}
{{- if contains $name .Release.Name -}}
{{- .Release.Name | trunc 63 | trimSuffix "-" -}}
{{- else -}}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" -}}
{{- end -}}
{{- end -}}
{{- end -}}

{{- define "cas.labels" -}}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | trunc 63 | trimSuffix "-" }}
app.kubernetes.io/name: {{ include "cas.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end -}}

{{- define "cas.selectorLabels" -}}
app.kubernetes.io/name: {{ include "cas.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}

{{- define "cas.serviceAccountName" -}}
{{- include "cas.fullname" . -}}
{{- end -}}

{{/*
Environment shared by every component.

The database DSN comes from a Secret rather than a value so it never lands in
`helm get values` output or in a CI log (CONVENTIONS §4).
*/}}
{{- define "cas.env" -}}
- name: CAS_ENV
  value: prod
- name: CAS_SOURCES__REGIONS
  value: {{ .Values.region | quote }}
- name: CAS_SCHEDULER__INTERVAL_S
  value: {{ .Values.scheduler.intervalSeconds | quote }}
- name: CAS_SCHEDULER__SOLVER_TIME_LIMIT_S
  value: {{ .Values.scheduler.solverTimeLimitSeconds | quote }}
- name: CAS_SCHEDULER__CAPACITY_CORES
  value: {{ .Values.scheduler.capacityCores | quote }}
- name: CAS_SCHEDULER__CAPACITY_MEM_GB
  value: {{ .Values.scheduler.capacityMemGb | quote }}
- name: CAS_GUARD__INTERVAL_S
  value: {{ .Values.guard.intervalSeconds | quote }}
- name: CAS_REDIS__URL
  value: {{ .Values.redis.url | quote }}
- name: CAS_DB__HOST
  value: {{ .Values.database.host | quote }}
- name: CAS_DB__PORT
  value: {{ .Values.database.port | quote }}
- name: CAS_DB__USER
  value: {{ .Values.database.user | quote }}
- name: CAS_DB__NAME
  value: {{ .Values.database.name | quote }}
- name: CAS_DB__PASSWORD
  valueFrom:
    secretKeyRef:
      name: {{ .Values.database.existingSecret | default (printf "%s-db" (include "cas.fullname" .)) }}
      key: {{ .Values.database.secretKey }}
{{- end -}}
