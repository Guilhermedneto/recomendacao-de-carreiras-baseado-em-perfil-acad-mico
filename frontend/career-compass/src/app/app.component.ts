import { Component, signal } from '@angular/core';
import { HttpClient, HttpClientModule } from '@angular/common/http';
import { FormsModule } from '@angular/forms';
import { CommonModule } from '@angular/common';
import { StudentInput, PredictionResponse } from './models/career.model';

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [CommonModule, FormsModule, HttpClientModule],
  templateUrl: './app.component.html',
  styleUrl: './app.component.scss'
})
export class AppComponent {
  loading = signal(false);
  result  = signal<PredictionResponse | null>(null);
  error   = signal<string | null>(null);

  form: StudentInput = {
    gender: 0,
    part_time_job: 0,
    absence_days: 0,
    extracurricular_activities: 0,
    weekly_self_study_hours: 10,
    math_score: 75,
    history_score: 75,
    physics_score: 75,
    chemistry_score: 75,
    biology_score: 75,
    english_score: 75,
    geography_score: 75,
  };

  readonly subjects = [
    { key: 'math_score',      label: 'Matemática',  icon: '📐' },
    { key: 'physics_score',   label: 'Física',      icon: '⚛️' },
    { key: 'chemistry_score', label: 'Química',     icon: '🧪' },
    { key: 'biology_score',   label: 'Biologia',    icon: '🧬' },
    { key: 'history_score',   label: 'História',    icon: '📜' },
    { key: 'english_score',   label: 'Inglês',      icon: '🌐' },
    { key: 'geography_score', label: 'Geografia',   icon: '🗺️' },
  ];

  readonly careerIcons: Record<string, string> = {
    'Accountant':             '🧾',
    'Artist':                 '🎨',
    'Banker':                 '🏦',
    'Business Owner':         '💼',
    'Construction Engineer':  '🏗️',
    'Designer':               '✏️',
    'Doctor':                 '⚕️',
    'Game Developer':         '🎮',
    'Government Officer':     '🏛️',
    'Lawyer':                 '⚖️',
    'Real Estate Developer':  '🏢',
    'Scientist':              '🔬',
    'Software Engineer':      '💻',
    'Stock Investor':         '📈',
    'Teacher':                '📚',
    'Writer':                 '✍️',
  };

  readonly careerTranslations: Record<string, string> = {
    'Accountant':             'Contador(a)',
    'Artist':                 'Artista',
    'Banker':                 'Bancário(a)',
    'Business Owner':         'Empresário(a)',
    'Construction Engineer':  'Engenheiro(a) Civil',
    'Designer':               'Designer',
    'Doctor':                 'Médico(a)',
    'Game Developer':         'Desenvolvedor(a) de Jogos',
    'Government Officer':     'Servidor(a) Público(a)',
    'Lawyer':                 'Advogado(a)',
    'Real Estate Developer':  'Corretor(a) Imobiliário(a)',
    'Scientist':              'Cientista',
    'Software Engineer':      'Engenheiro(a) de Software',
    'Stock Investor':         'Investidor(a)',
    'Teacher':                'Professor(a)',
    'Writer':                 'Escritor(a)',
  };

  constructor(private http: HttpClient) {}

  getScore(key: string): number {
    return (this.form as any)[key] as number;
  }

  setScore(key: string, value: number): void {
    (this.form as any)[key] = value;
  }

  getIcon(career: string): string {
    return this.careerIcons[career] ?? '🎯';
  }

  translate(career: string): string {
    return this.careerTranslations[career] ?? career;
  }

  getBarWidth(prob: number): string {
    return `${Math.round(prob * 100)}%`;
  }

  getConfidenceLabel(confidence: number): string {
    const pct = confidence * 100;
    if (pct >= 70) return 'Alta confiança';
    if (pct >= 45) return 'Média confiança';
    return 'Baixa confiança';
  }

  getConfidenceClass(confidence: number): string {
    const pct = confidence * 100;
    if (pct >= 70) return 'high';
    if (pct >= 45) return 'medium';
    return 'low';
  }

  submit(): void {
    this.loading.set(true);
    this.error.set(null);
    this.result.set(null);

    this.http.post<PredictionResponse>('http://localhost:8000/predict', this.form)
      .subscribe({
        next:  (res) => { this.result.set(res); this.loading.set(false); },
        error: ()    => { this.error.set('Não foi possível conectar à API. Verifique se o servidor está rodando.'); this.loading.set(false); },
      });
  }

  reset(): void {
    this.result.set(null);
    this.error.set(null);
  }
}
