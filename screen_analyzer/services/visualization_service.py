"""
Visualization service for generating charts and graphs from analysis results.
"""

import os
from typing import Dict, List, Optional, Union
from pathlib import Path
import json

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import seaborn as sns
    import pandas as pd
    import numpy as np
    from matplotlib.colors import CSS4_COLORS
    VISUALIZATION_AVAILABLE = True
except ImportError:
    VISUALIZATION_AVAILABLE = False

from ..config.settings import Config
from ..utils.exceptions import VisualizationError
from ..utils.logger import logger


class VisualizationService:
    """Service for generating visualizations from analysis results."""
    
    def __init__(self, config: Config):
        self.config = config
        self._validate_dependencies()
        self._setup_plotting_style()
    
    def _validate_dependencies(self) -> None:
        """Validate required visualization dependencies."""
        if not VISUALIZATION_AVAILABLE:
            logger.warning("Visualization libraries not available. Install matplotlib, seaborn, and pandas for charts.")
            raise ImportError("Visualization libraries not available")
    
    def _setup_plotting_style(self) -> None:
        """Setup matplotlib and seaborn plotting styles."""
        try:
            # Set style
            plt.style.use('default')
            sns.set_palette("husl")
            sns.set_style("whitegrid")
            
            # Configure matplotlib
            plt.rcParams['figure.figsize'] = (12, 8)
            plt.rcParams['font.size'] = 10
            plt.rcParams['axes.titlesize'] = 14
            plt.rcParams['axes.labelsize'] = 12
            
            logger.debug("Visualization style configured")
        except Exception as e:
            logger.warning(f"Failed to setup plotting style: {e}")
    
    def generate_analysis_visualizations(self, analysis_results: Dict, output_dir: str) -> Dict[str, str]:
        """
        Generate comprehensive visualizations for analysis results.
        
        Args:
            analysis_results: Complete analysis results dictionary
            output_dir: Directory to save visualization files
            
        Returns:
            Dictionary mapping visualization type to file path
        """
        if not VISUALIZATION_AVAILABLE:
            raise VisualizationError("Visualization libraries not available")
        
        try:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            visualizations = {}
            
            # Add timestamp for unique file names
            from datetime import datetime
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            
            # Generate timeline visualization
            if 'timeline' in analysis_results:
                try:
                    timeline_path = self._create_timeline_visualization(
                        analysis_results['timeline'], output_path, timestamp
                    )
                    if timeline_path and timeline_path.exists():
                        visualizations['timeline_chart'] = str(timeline_path)
                except Exception as e:
                    logger.error(f"Timeline visualization failed: {e}")
            
            # Generate content category distribution
            if 'visual_analysis' in analysis_results:
                try:
                    category_path = self._create_category_distribution_chart(
                        analysis_results['visual_analysis'], output_path, timestamp
                    )
                    if category_path and category_path.exists():
                        visualizations['category_chart'] = str(category_path)
                except Exception as e:
                    logger.error(f"Category chart failed: {e}")
            
            # Generate language distribution chart
            if 'timeline' in analysis_results:
                try:
                    language_path = self._create_language_distribution_chart(
                        analysis_results['timeline'], output_path, timestamp
                    )
                    if language_path and language_path.exists():
                        visualizations['language_chart'] = str(language_path)
                except Exception as e:
                    logger.error(f"Language chart failed: {e}")
            
            # Generate activity timeline
            if 'timeline' in analysis_results:
                try:
                    activity_path = self._create_activity_timeline_chart(
                        analysis_results['timeline'], output_path, timestamp
                    )
                    if activity_path and activity_path.exists():
                        visualizations['activity_timeline'] = str(activity_path)
                except Exception as e:
                    logger.error(f"Activity timeline failed: {e}")
            
            # Generate confidence scores distribution
            if 'timeline' in analysis_results:
                try:
                    confidence_path = self._create_confidence_distribution_chart(
                        analysis_results['timeline'], output_path, timestamp
                    )
                    if confidence_path and confidence_path.exists():
                        visualizations['confidence_chart'] = str(confidence_path)
                except Exception as e:
                    logger.error(f"Confidence chart failed: {e}")
            
            # Generate comprehensive dashboard
            try:
                dashboard_path = self._create_analysis_dashboard(
                    analysis_results, output_path, timestamp
                )
                if dashboard_path and dashboard_path.exists():
                    visualizations['dashboard'] = str(dashboard_path)
            except Exception as e:
                logger.error(f"Dashboard creation failed: {e}")
            
            # Generate data export
            try:
                export_path = self._export_timeline_data(
                    analysis_results.get('timeline', []), output_path, timestamp
                )
                if export_path and export_path.exists():
                    visualizations['data_export'] = str(export_path)
            except Exception as e:
                logger.error(f"Data export failed: {e}")
            
            logger.info(f"Generated {len(visualizations)} visualizations")
            return visualizations
            
        except Exception as e:
            logger.error(f"Visualization generation failed: {e}")
            # Return partial results instead of failing completely
            return visualizations if 'visualizations' in locals() else {}
    
    def _create_timeline_visualization(self, timeline_data: List[Dict], output_path: Path, timestamp: str = '') -> Path:
        """Create timeline visualization showing content over time."""
        try:
            # Extract data for plotting
            timestamps = [entry.get('timestamp', 0) for entry in timeline_data]
            categories = [entry.get('content_category', 'other') for entry in timeline_data]
            text_present = [1 if entry.get('extracted_text') else 0 for entry in timeline_data]
            
            # Create figure with subplots
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
            
            # Plot 1: Content categories over time
            unique_categories = list(set(categories))
            colors = plt.cm.Set3(np.linspace(0, 1, len(unique_categories)))
            
            for i, category in enumerate(unique_categories):
                category_timestamps = [t for t, c in zip(timestamps, categories) if c == category]
                if category_timestamps:
                    ax1.scatter(category_timestamps, [i] * len(category_timestamps), 
                               c=[colors[i]], label=category, alpha=0.7, s=50)
            
            ax1.set_xlabel('Time (seconds)')
            ax1.set_ylabel('Content Category')
            ax1.set_title('Content Categories Over Time')
            if any(ax1.get_legend_handles_labels()[0]):
                ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            ax1.grid(True, alpha=0.3)
            
            # Plot 2: Text presence over time
            ax2.plot(timestamps, text_present, 'b-', alpha=0.7, linewidth=2)
            ax2.fill_between(timestamps, text_present, alpha=0.3, color='blue')
            ax2.set_xlabel('Time (seconds)')
            ax2.set_ylabel('Text Present (1/0)')
            ax2.set_title('Text Detection Over Time')
            ax2.grid(True, alpha=0.3)
            
            try:
                plt.tight_layout()
            except Exception:
                # Fallback if tight_layout fails
                pass
            
            # Save plot
            filename = f'timeline_visualization_{timestamp}.png' if timestamp else 'timeline_visualization.png'
            output_file = output_path / filename
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.debug(f"Timeline visualization saved to {output_file}")
            return output_file
            
        except Exception as e:
            logger.error(f"Failed to create timeline visualization: {e}")
            raise VisualizationError(f"Timeline visualization failed: {e}")
    
    def _create_category_distribution_chart(self, visual_analysis: Dict, output_path: Path, timestamp: str = '') -> Path:
        """Create pie chart showing content category distribution."""
        try:
            categories = visual_analysis.get('content_categories', {})
            
            if not categories or sum(categories.values()) == 0:
                logger.warning("No content categories found for visualization")
                # Create a placeholder chart
                fig, ax = plt.subplots(figsize=(10, 8))
                ax.text(0.5, 0.5, 'No Content Categories\nDetected', ha='center', va='center', fontsize=16)
                ax.set_title('Content Category Distribution', fontsize=16, fontweight='bold')
                ax.axis('off')
                
                filename = f'category_distribution_{timestamp}.png' if timestamp else 'category_distribution.png'
                output_file = output_path / filename
                plt.savefig(output_file, dpi=300, bbox_inches='tight')
                plt.close()
                return output_file
            
            # Prepare data
            labels = list(categories.keys())
            sizes = list(categories.values())
            
            # Create pie chart
            fig, ax = plt.subplots(figsize=(10, 8))
            
            # Use a color palette
            colors = plt.cm.Set3(np.linspace(0, 1, len(labels)))
            
            wedges, texts, autotexts = ax.pie(sizes, labels=labels, autopct='%1.1f%%',
                                             colors=colors, startangle=90)
            
            # Enhance text
            for autotext in autotexts:
                autotext.set_color('white')
                autotext.set_fontweight('bold')
            
            ax.set_title('Content Category Distribution', fontsize=16, fontweight='bold')
            
            # Add legend
            ax.legend(wedges, labels, title="Categories", loc="center left", bbox_to_anchor=(1, 0, 0.5, 1))
            
            try:
                plt.tight_layout()
            except Exception:
                # Fallback if tight_layout fails
                pass
            
            # Save plot
            filename = f'category_distribution_{timestamp}.png' if timestamp else 'category_distribution.png'
            output_file = output_path / filename
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.debug(f"Category distribution chart saved to {output_file}")
            return output_file
            
        except Exception as e:
            logger.error(f"Failed to create category distribution chart: {e}")
            raise VisualizationError(f"Category chart failed: {e}")
    
    def _create_language_distribution_chart(self, timeline_data: List[Dict], output_path: Path, timestamp: str = '') -> Path:
        """Create bar chart showing language distribution."""
        try:
            # Count languages
            language_counts = {}
            for entry in timeline_data:
                lang = entry.get('text_language', 'unknown')
                if lang != 'unknown':
                    language_counts[lang] = language_counts.get(lang, 0) + 1
            
            if not language_counts:
                logger.warning("No language data found for visualization")
                # Create a placeholder chart
                fig, ax = plt.subplots(figsize=(12, 8))
                ax.text(0.5, 0.5, 'No Language Data\nDetected', ha='center', va='center', fontsize=16)
                ax.set_title('Language Distribution in Extracted Text', fontsize=16, fontweight='bold')
                ax.axis('off')
                
                filename = f'language_distribution_{timestamp}.png' if timestamp else 'language_distribution.png'
                output_file = output_path / filename
                plt.savefig(output_file, dpi=300, bbox_inches='tight')
                plt.close()
                return output_file
            
            # Prepare data
            languages = list(language_counts.keys())
            counts = list(language_counts.values())
            
            # Create bar chart
            fig, ax = plt.subplots(figsize=(12, 8))
            
            bars = ax.bar(languages, counts, color=plt.cm.Set3(np.linspace(0, 1, len(languages))))
            
            # Add value labels on bars
            for bar, count in zip(bars, counts):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                       f'{count}', ha='center', va='bottom', fontweight='bold')
            
            ax.set_xlabel('Language', fontsize=12)
            ax.set_ylabel('Number of Frames', fontsize=12)
            ax.set_title('Language Distribution in Extracted Text', fontsize=16, fontweight='bold')
            ax.grid(True, alpha=0.3)
            
            # Rotate x-axis labels if needed
            plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
            
            plt.tight_layout()
            
            # Save plot
            filename = f'language_distribution_{timestamp}.png' if timestamp else 'language_distribution.png'
            output_file = output_path / filename
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.debug(f"Language distribution chart saved to {output_file}")
            return output_file
            
        except Exception as e:
            logger.error(f"Failed to create language distribution chart: {e}")
            raise VisualizationError(f"Language chart failed: {e}")
    
    def _create_activity_timeline_chart(self, timeline_data: List[Dict], output_path: Path, timestamp: str = '') -> Path:
        """Create activity timeline showing different activities over time."""
        try:
            # Group activities by time windows
            time_window = 30  # 30 second windows
            activity_windows = {}
            
            for entry in timeline_data:
                timestamp = entry.get('timestamp', 0)
                window_start = int(timestamp // time_window) * time_window
                category = entry.get('content_category', 'other')
                
                if window_start not in activity_windows:
                    activity_windows[window_start] = {}
                
                activity_windows[window_start][category] = activity_windows[window_start].get(category, 0) + 1
            
            # Prepare data for stacked bar chart
            time_windows = sorted(activity_windows.keys())
            categories = list(set([cat for window in activity_windows.values() for cat in window.keys()]))
            
            # Create stacked bar chart
            fig, ax = plt.subplots(figsize=(16, 8))
            
            # Prepare data for each category
            bottom = np.zeros(len(time_windows))
            colors = plt.cm.Set3(np.linspace(0, 1, len(categories)))
            
            for i, category in enumerate(categories):
                values = [activity_windows.get(tw, {}).get(category, 0) for tw in time_windows]
                ax.bar(time_windows, values, bottom=bottom, label=category, 
                      color=colors[i], alpha=0.8)
                bottom += values
            
            ax.set_xlabel('Time (seconds)', fontsize=12)
            ax.set_ylabel('Activity Count', fontsize=12)
            ax.set_title('Activity Timeline (30s Windows)', fontsize=16, fontweight='bold')
            if any(ax.get_legend_handles_labels()[0]):
                ax.legend(title="Categories", bbox_to_anchor=(1.05, 1), loc='upper left')
            ax.grid(True, alpha=0.3)
            
            try:
                plt.tight_layout()
            except Exception:
                # Fallback if tight_layout fails
                pass
            
            # Save plot
            filename = f'activity_timeline_{timestamp}.png' if timestamp else 'activity_timeline.png'
            output_file = output_path / filename
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.debug(f"Activity timeline chart saved to {output_file}")
            return output_file
            
        except Exception as e:
            logger.error(f"Failed to create activity timeline chart: {e}")
            raise VisualizationError(f"Activity timeline failed: {e}")
    
    def _create_confidence_distribution_chart(self, timeline_data: List[Dict], output_path: Path, timestamp: str = '') -> Path:
        """Create histogram showing confidence score distribution."""
        try:
            # Extract confidence scores
            confidence_scores = [entry.get('confidence_score', 0) for entry in timeline_data 
                               if entry.get('confidence_score', 0) > 0]
            
            if not confidence_scores:
                logger.warning("No confidence scores found for visualization")
                # Create a placeholder chart
                fig, ax = plt.subplots(figsize=(10, 8))
                ax.text(0.5, 0.5, 'No Confidence Scores\nAvailable', ha='center', va='center', fontsize=16)
                ax.set_title('Confidence Score Distribution', fontsize=16, fontweight='bold')
                ax.axis('off')
                
                filename = f'confidence_distribution_{timestamp}.png' if timestamp else 'confidence_distribution.png'
                output_file = output_path / filename
                plt.savefig(output_file, dpi=300, bbox_inches='tight')
                plt.close()
                return output_file
            
            # Create histogram
            fig, ax = plt.subplots(figsize=(10, 8))
            
            ax.hist(confidence_scores, bins=20, color='skyblue', alpha=0.7, edgecolor='black')
            ax.axvline(np.mean(confidence_scores), color='red', linestyle='--', 
                      label=f'Mean: {np.mean(confidence_scores):.2f}')
            ax.axvline(np.median(confidence_scores), color='green', linestyle='--', 
                      label=f'Median: {np.median(confidence_scores):.2f}')
            
            ax.set_xlabel('Confidence Score', fontsize=12)
            ax.set_ylabel('Frequency', fontsize=12)
            ax.set_title('Confidence Score Distribution', fontsize=16, fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            try:
                plt.tight_layout()
            except Exception:
                # Fallback if tight_layout fails
                pass
            
            # Save plot
            filename = f'confidence_distribution_{timestamp}.png' if timestamp else 'confidence_distribution.png'
            output_file = output_path / filename
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.debug(f"Confidence distribution chart saved to {output_file}")
            return output_file
            
        except Exception as e:
            logger.error(f"Failed to create confidence distribution chart: {e}")
            raise VisualizationError(f"Confidence chart failed: {e}")
    
    def _create_analysis_dashboard(self, analysis_results: Dict, output_path: Path, timestamp: str = '') -> Path:
        """Create a comprehensive dashboard with multiple charts."""
        try:
            # Create figure with subplots
            fig = plt.figure(figsize=(20, 16))
            
            # Create grid layout
            gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
            
            # 1. Summary statistics (top left)
            ax1 = fig.add_subplot(gs[0, 0])
            self._plot_summary_stats(ax1, analysis_results)
            
            # 2. Content categories (top center)
            ax2 = fig.add_subplot(gs[0, 1])
            self._plot_content_categories(ax2, analysis_results)
            
            # 3. Language distribution (top right)
            ax3 = fig.add_subplot(gs[0, 2])
            self._plot_language_summary(ax3, analysis_results)
            
            # 4. Timeline overview (middle row, full width)
            ax4 = fig.add_subplot(gs[1, :])
            self._plot_timeline_overview(ax4, analysis_results)
            
            # 5. Performance metrics (bottom left)
            ax5 = fig.add_subplot(gs[2, 0])
            self._plot_performance_metrics(ax5, analysis_results)
            
            # 6. Key insights (bottom center)
            ax6 = fig.add_subplot(gs[2, 1])
            self._plot_key_insights(ax6, analysis_results)
            
            # 7. Recommendations (bottom right)
            ax7 = fig.add_subplot(gs[2, 2])
            self._plot_recommendations(ax7, analysis_results)
            
            # Add main title
            fig.suptitle('Screen Activity Analysis Dashboard', fontsize=20, fontweight='bold')
            
            try:
                plt.tight_layout()
            except Exception:
                # Fallback if tight_layout fails
                pass
            
            # Save dashboard
            filename = f'analysis_dashboard_{timestamp}.png' if timestamp else 'analysis_dashboard.png'
            output_file = output_path / filename
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.debug(f"Analysis dashboard saved to {output_file}")
            return output_file
            
        except Exception as e:
            logger.error(f"Failed to create analysis dashboard: {e}")
            raise VisualizationError(f"Dashboard creation failed: {e}")
    
    def _plot_summary_stats(self, ax, analysis_results: Dict):
        """Plot summary statistics."""
        try:
            video_info = analysis_results.get('video_info', {})
            stats = analysis_results.get('statistics', {})
            
            # Create summary text
            summary_text = f"""
Video Duration: {video_info.get('duration_formatted', 'Unknown')}
Resolution: {video_info.get('width', 0)}x{video_info.get('height', 0)}
Total Frames: {stats.get('processing', {}).get('total_frames', 0)}
Text Frames: {stats.get('processing', {}).get('frames_with_text', 0)}
Audio Segments: {stats.get('processing', {}).get('successful_audio_segments', 0)}
            """.strip()
            
            ax.text(0.1, 0.9, summary_text, transform=ax.transAxes, fontsize=10,
                   verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
            ax.set_title('Summary Statistics', fontweight='bold')
            ax.axis('off')
            
        except Exception as e:
            logger.warning(f"Failed to plot summary stats: {e}")
            ax.text(0.5, 0.5, 'Summary data unavailable', ha='center', va='center')
            ax.axis('off')
    
    def _plot_content_categories(self, ax, analysis_results: Dict):
        """Plot content categories."""
        try:
            categories = analysis_results.get('visual_analysis', {}).get('content_categories', {})
            
            if categories:
                labels = list(categories.keys())
                sizes = list(categories.values())
                colors = plt.cm.Set3(np.linspace(0, 1, len(labels)))
                
                ax.pie(sizes, labels=labels, autopct='%1.1f%%', colors=colors, startangle=90)
                ax.set_title('Content Categories', fontweight='bold')
            else:
                ax.text(0.5, 0.5, 'No category data', ha='center', va='center')
                ax.axis('off')
                
        except Exception as e:
            logger.warning(f"Failed to plot content categories: {e}")
            ax.text(0.5, 0.5, 'Category data unavailable', ha='center', va='center')
            ax.axis('off')
    
    def _plot_language_summary(self, ax, analysis_results: Dict):
        """Plot language summary."""
        try:
            timeline = analysis_results.get('timeline', [])
            languages = {}
            
            for entry in timeline:
                lang = entry.get('text_language', 'unknown')
                if lang != 'unknown':
                    languages[lang] = languages.get(lang, 0) + 1
            
            if languages:
                langs = list(languages.keys())
                counts = list(languages.values())
                
                bars = ax.bar(langs, counts, color='lightcoral')
                ax.set_title('Language Distribution', fontweight='bold')
                ax.set_ylabel('Frame Count')
                
                # Rotate labels
                plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
            else:
                ax.text(0.5, 0.5, 'No language data', ha='center', va='center')
                ax.axis('off')
                
        except Exception as e:
            logger.warning(f"Failed to plot language summary: {e}")
            ax.text(0.5, 0.5, 'Language data unavailable', ha='center', va='center')
            ax.axis('off')
    
    def _plot_timeline_overview(self, ax, analysis_results: Dict):
        """Plot timeline overview."""
        try:
            timeline = analysis_results.get('timeline', [])
            
            if timeline:
                timestamps = [entry.get('timestamp', 0) for entry in timeline]
                categories = [entry.get('content_category', 'other') for entry in timeline]
                
                # Create scatter plot
                unique_cats = list(set(categories))
                colors = plt.cm.Set3(np.linspace(0, 1, len(unique_cats)))
                
                for i, cat in enumerate(unique_cats):
                    cat_times = [t for t, c in zip(timestamps, categories) if c == cat]
                    if cat_times:
                        ax.scatter(cat_times, [i] * len(cat_times), c=[colors[i]], 
                                 label=cat, alpha=0.7, s=30)
                
                ax.set_xlabel('Time (seconds)')
                ax.set_ylabel('Content Category')
                ax.set_title('Timeline Overview', fontweight='bold')
                ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
                ax.grid(True, alpha=0.3)
            else:
                ax.text(0.5, 0.5, 'No timeline data', ha='center', va='center')
                ax.axis('off')
                
        except Exception as e:
            logger.warning(f"Failed to plot timeline overview: {e}")
            ax.text(0.5, 0.5, 'Timeline data unavailable', ha='center', va='center')
            ax.axis('off')
    
    def _plot_performance_metrics(self, ax, analysis_results: Dict):
        """Plot performance metrics."""
        try:
            insights = analysis_results.get('insights', {})
            summary = insights.get('summary', {}).get('summary', {})
            
            metrics = {
                'Productivity': summary.get('productivity_score', 0.5),
                'Focus': summary.get('focus_score', 0.5)
            }
            
            if metrics:
                categories = list(metrics.keys())
                values = list(metrics.values())
                colors = ['lightgreen' if v > 0.5 else 'lightcoral' for v in values]
                
                bars = ax.bar(categories, values, color=colors, alpha=0.8)
                ax.set_ylim(0, 1)
                ax.set_title('Performance Metrics', fontweight='bold')
                ax.set_ylabel('Score (0-1)')
                
                # Add value labels
                for bar, value in zip(bars, values):
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                           f'{value:.2f}', ha='center', va='bottom', fontweight='bold')
            else:
                ax.text(0.5, 0.5, 'No performance data', ha='center', va='center')
                ax.axis('off')
                
        except Exception as e:
            logger.warning(f"Failed to plot performance metrics: {e}")
            ax.text(0.5, 0.5, 'Performance data unavailable', ha='center', va='center')
            ax.axis('off')
    
    def _plot_key_insights(self, ax, analysis_results: Dict):
        """Plot key insights."""
        try:
            insights = analysis_results.get('insights', {})
            key_findings = insights.get('key_findings', [])
            
            if key_findings:
                # Limit to top 5 insights
                display_findings = key_findings[:5]
                
                y_pos = np.arange(len(display_findings))
                ax.barh(y_pos, [1] * len(display_findings), color='lightblue', alpha=0.8)
                ax.set_yticks(y_pos)
                ax.set_yticklabels([f"• {finding[:40]}..." if len(finding) > 40 else f"• {finding}" 
                                   for finding in display_findings])
                ax.set_xlim(0, 1.2)
                ax.set_title('Key Findings', fontweight='bold')
                ax.axis('off')
            else:
                ax.text(0.5, 0.5, 'No insights data', ha='center', va='center')
                ax.axis('off')
                
        except Exception as e:
            logger.warning(f"Failed to plot key insights: {e}")
            ax.text(0.5, 0.5, 'Insights data unavailable', ha='center', va='center')
            ax.axis('off')
    
    def _plot_recommendations(self, ax, analysis_results: Dict):
        """Plot recommendations."""
        try:
            insights = analysis_results.get('insights', {})
            recommendations = insights.get('recommendations', [])
            
            if recommendations:
                # Limit to top 5 recommendations
                display_recs = recommendations[:5]
                
                y_pos = np.arange(len(display_recs))
                ax.barh(y_pos, [1] * len(display_recs), color='lightyellow', alpha=0.8)
                ax.set_yticks(y_pos)
                ax.set_yticklabels([f"• {rec[:40]}..." if len(rec) > 40 else f"• {rec}" 
                                   for rec in display_recs])
                ax.set_xlim(0, 1.2)
                ax.set_title('Recommendations', fontweight='bold')
                ax.axis('off')
            else:
                ax.text(0.5, 0.5, 'No recommendations', ha='center', va='center')
                ax.axis('off')
                
        except Exception as e:
            logger.warning(f"Failed to plot recommendations: {e}")
            ax.text(0.5, 0.5, 'Recommendations unavailable', ha='center', va='center')
            ax.axis('off')
    
    def _export_timeline_data(self, timeline_data: List[Dict], output_path: Path, timestamp: str = '') -> Path:
        """Export timeline data to CSV format."""
        try:
            if not timeline_data:
                logger.warning("No timeline data to export")
                return None
            
            # Convert timeline data to pandas DataFrame
            export_data = []
            for entry in timeline_data:
                row = {
                    'timestamp': entry.get('timestamp', 0),
                    'timestamp_formatted': entry.get('timestamp_formatted', ''),
                    'content_category': entry.get('content_category', 'other'),
                    'extracted_text': entry.get('extracted_text', ''),
                    'text_language': entry.get('text_language', 'unknown'),
                    'audio_text': entry.get('audio_text', ''),
                    'audio_language': entry.get('audio_language', 'unknown'),
                    'confidence_score': entry.get('confidence_score', 0.0),
                    'frame_path': entry.get('frame_path', '')
                }
                
                # Add top labels if available
                labels = entry.get('labels', [])
                if labels:
                    row['top_labels'] = ', '.join([label.get('description', '') for label in labels[:3]])
                    row['top_label_confidences'] = ', '.join([f"{label.get('confidence', 0):.2f}" for label in labels[:3]])
                else:
                    row['top_labels'] = ''
                    row['top_label_confidences'] = ''
                
                # Add detected objects if available
                objects = entry.get('objects', [])
                if objects:
                    row['detected_objects'] = ', '.join([obj.get('name', '') for obj in objects[:3]])
                else:
                    row['detected_objects'] = ''
                
                export_data.append(row)
            
            # Create DataFrame and save to CSV
            df = pd.DataFrame(export_data)
            filename = f'timeline_data_{timestamp}.csv' if timestamp else 'timeline_data.csv'
            output_file = output_path / filename
            df.to_csv(output_file, index=False, encoding='utf-8')
            
            logger.debug(f"Timeline data exported to {output_file}")
            return output_file
            
        except Exception as e:
            logger.error(f"Failed to export timeline data: {e}")
            return None
