import { Injectable } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';
import { StudentInput, PredictionResponse } from '../models/career.model';

@Injectable({ providedIn: 'root' })
export class CareerService {
  private readonly api = 'http://localhost:8000';

  constructor(private http: HttpClient) {}

  predict(student: StudentInput): Observable<PredictionResponse> {
    return this.http.post<PredictionResponse>(`${this.api}/predict`, student);
  }

  getCareers(): Observable<{ careers: string[] }> {
    return this.http.get<{ careers: string[] }>(`${this.api}/careers`);
  }
}
