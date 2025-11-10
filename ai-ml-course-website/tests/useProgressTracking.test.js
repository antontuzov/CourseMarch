import { renderHook, act } from '@testing-library/react';

// Simple test for useProgressTracking hook without testing library
console.log('Testing useProgressTracking hook...');

// Since we can't easily test React hooks in Node.js without a testing library,
// we'll just verify the hook exports correctly
import useProgressTracking from '../src/hooks/useProgressTracking';

if (typeof useProgressTracking === 'function') {
  console.log('✓ useProgressTracking is correctly exported as a function');
} else {
  console.error('✗ useProgressTracking is not correctly exported');
}

console.log('useProgressTracking test completed.');

describe('useProgressTracking', () => {
  beforeEach(() => {
    localStorage.clear();
  });

  test('should initialize with empty progress', () => {
    const { result } = renderHook(() => useProgressTracking());
    
    expect(result.current.progress.completedLessons).toEqual([]);
    expect(result.current.progress.exerciseScores).toEqual({});
    expect(result.current.progress.timeSpent).toEqual({});
    expect(result.current.progress.assessmentScores).toEqual({});
    expect(result.current.progress.projectStatus).toEqual({});
  });

  test('should mark lesson as complete', () => {
    const { result } = renderHook(() => useProgressTracking());
    
    act(() => {
      result.current.markLessonComplete(1);
    });
    
    expect(result.current.progress.completedLessons).toContain(1);
  });

  test('should record exercise score', () => {
    const { result } = renderHook(() => useProgressTracking());
    const exerciseId = 'exercise1';
    const score = 85;
    
    act(() => {
      result.current.recordExerciseScore(exerciseId, score);
    });
    
    expect(result.current.progress.exerciseScores[exerciseId]).toBe(score);
  });

  test('should record time spent', () => {
    const { result } = renderHook(() => useProgressTracking());
    const topicId = 'topic1';
    const minutes = 30;
    
    act(() => {
      result.current.recordTimeSpent(topicId, minutes);
    });
    
    expect(result.current.progress.timeSpent[topicId]).toBe(minutes);
  });
});