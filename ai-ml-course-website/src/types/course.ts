export interface CourseExample {
  javascript: string[];
  python: string[];
}

export interface CourseTopic {
  week: number;
  title: string;
  topics: string[];
  examples: CourseExample;
}

export interface CourseModule {
  id: string;
  title: string;
  duration: string;
  color: string;
  weeks: CourseTopic[];
}

export interface CapstoneProject {
  id: string;
  title: string;
  description: string;
  week: number;
  technologies: string[];
  status: 'not_started' | 'in_progress' | 'completed';
}

export interface CourseStructure {
  title: string;
  duration: string;
  prerequisites: string[];
  modules: CourseModule[];
  capstoneProjects: CapstoneProject[];
}