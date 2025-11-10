import { useState, useEffect, useRef } from 'react';

interface ProgressData {
  completedLessons: number[];
  completedExercises: string[];
  exerciseScores: Record<string, number>;
  timeSpent: Record<string, number>;
  assessmentScores: Record<string, number>;
  projectStatus: Record<string, 'not_started' | 'in_progress' | 'completed'>;
}

const useProgressTracking = () => {
  const [progress, setProgress] = useState<ProgressData>({
    completedLessons: [],
    completedExercises: [],
    exerciseScores: {},
    timeSpent: {},
    assessmentScores: {},
    projectStatus: {
      "project-1": "not_started",
      "project-2": "not_started",
      "project-3": "not_started",
      "project-4": "not_started"
    }
  });

  // Time tracking refs
  const startTimeRef = useRef<number | null>(null);
  const currentTopicRef = useRef<string | null>(null);

  // In a real implementation, this would load from localStorage or a backend
  useEffect(() => {
    const savedProgress = localStorage.getItem('courseProgress');
    if (savedProgress) {
      setProgress(JSON.parse(savedProgress));
    }
  }, []);

  // In a real implementation, this would save to localStorage or a backend
  useEffect(() => {
    localStorage.setItem('courseProgress', JSON.stringify(progress));
  }, [progress]);

  const markLessonComplete = (lessonId: number) => {
    if (!progress.completedLessons.includes(lessonId)) {
      setProgress(prev => ({
        ...prev,
        completedLessons: [...prev.completedLessons, lessonId]
      }));
    }
  };

  const markLessonIncomplete = (lessonId: number) => {
    if (progress.completedLessons.includes(lessonId)) {
      setProgress(prev => ({
        ...prev,
        completedLessons: prev.completedLessons.filter(id => id !== lessonId)
      }));
    }
  };

  const markExerciseComplete = (exerciseId: string) => {
    if (!progress.completedExercises.includes(exerciseId)) {
      setProgress(prev => ({
        ...prev,
        completedExercises: [...prev.completedExercises, exerciseId]
      }));
    }
  };

  const markExerciseIncomplete = (exerciseId: string) => {
    if (progress.completedExercises.includes(exerciseId)) {
      setProgress(prev => ({
        ...prev,
        completedExercises: prev.completedExercises.filter(id => id !== exerciseId)
      }));
    }
  };

  const recordExerciseScore = (exerciseId: string, score: number) => {
    setProgress(prev => ({
      ...prev,
      exerciseScores: {
        ...prev.exerciseScores,
        [exerciseId]: score
      }
    }));
  };

  const recordTimeSpent = (topicId: string, minutes: number) => {
    setProgress(prev => ({
      ...prev,
      timeSpent: {
        ...prev.timeSpent,
        [topicId]: (prev.timeSpent[topicId] || 0) + minutes
      }
    }));
  };

  const recordAssessmentScore = (assessmentId: string, score: number) => {
    setProgress(prev => ({
      ...prev,
      assessmentScores: {
        ...prev.assessmentScores,
        [assessmentId]: score
      }
    }));
  };

  const updateProjectStatus = (projectId: string, status: 'not_started' | 'in_progress' | 'completed') => {
    setProgress(prev => ({
      ...prev,
      projectStatus: {
        ...prev.projectStatus,
        [projectId]: status
      }
    }));
  };

  const isLessonCompleted = (lessonId: number) => {
    return progress.completedLessons.includes(lessonId);
  };

  const isExerciseCompleted = (exerciseId: string) => {
    return progress.completedExercises.includes(exerciseId);
  };

  const getProjectStatus = (projectId: string) => {
    return progress.projectStatus[projectId] || 'not_started';
  };

  // Time tracking functions
  const startTracking = (topicId: string) => {
    startTimeRef.current = Date.now();
    currentTopicRef.current = topicId;
  };

  const stopTracking = () => {
    if (startTimeRef.current && currentTopicRef.current) {
      const endTime = Date.now();
      const minutesSpent = Math.round((endTime - startTimeRef.current) / 60000);
      
      if (minutesSpent > 0) {
        recordTimeSpent(currentTopicRef.current, minutesSpent);
      }
      
      startTimeRef.current = null;
      currentTopicRef.current = null;
    }
  };

  // Auto-save progress every 30 seconds
  useEffect(() => {
    const interval = setInterval(() => {
      localStorage.setItem('courseProgress', JSON.stringify(progress));
    }, 30000);
    
    return () => clearInterval(interval);
  }, [progress]);

  return {
    progress,
    markLessonComplete,
    markLessonIncomplete,
    markExerciseComplete,
    markExerciseIncomplete,
    recordExerciseScore,
    recordTimeSpent,
    recordAssessmentScore,
    updateProjectStatus,
    getProjectStatus,
    isLessonCompleted,
    isExerciseCompleted,
    startTracking,
    stopTracking
  };
};

export default useProgressTracking;