import { Component, type ErrorInfo, type ReactNode } from "react";
import { AlertTriangle, RotateCcw } from "lucide-react";

interface ErrorBoundaryProps {
  children: ReactNode;
  title?: string;
  description?: string;
  onReset?: () => void;
}

interface ErrorBoundaryState {
  hasError: boolean;
  errorMessage: string;
}

export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  public state: ErrorBoundaryState = {
    hasError: false,
    errorMessage: "",
  };

  public static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return {
      hasError: true,
      errorMessage: error.message || "Erreur inattendue lors du rendu.",
    };
  }

  public componentDidCatch(_error: Error, _info: ErrorInfo): void {
    // Capture silencieuse volontaire : le message est affiché dans l'UI de repli.
  }

  private handleReset = (): void => {
    this.setState({ hasError: false, errorMessage: "" });
    this.props.onReset?.();
  };

  public render(): ReactNode {
    if (!this.state.hasError) {
      return this.props.children;
    }

    return (
      <div className="fallback-stage" role="alert">
        <div className="fallback-card">
          <AlertTriangle size={24} aria-hidden="true" className="fallback-icon" />
          <h3>{this.props.title ?? "Affichage 3D indisponible"}</h3>
          <p>
            {this.props.description ??
              "Le moteur graphique WebGL ou le maillage anatomique n'a pas pu être initialisé sur cette session."}
          </p>
          {this.state.errorMessage && (
            <code className="fallback-detail">{this.state.errorMessage}</code>
          )}
          <button type="button" className="btn-secondary-dark" onClick={this.handleReset}>
            <RotateCcw size={15} aria-hidden="true" />
            Réessayer
          </button>
        </div>
      </div>
    );
  }
}
