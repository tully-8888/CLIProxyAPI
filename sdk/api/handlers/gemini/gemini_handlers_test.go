package gemini

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/router-for-me/CLIProxyAPI/v6/sdk/api/handlers"
)

func TestGeminiHandler_UnknownMethod_Returns404(t *testing.T) {
	gin.SetMode(gin.TestMode)

	h := NewGeminiAPIHandler(nil)
	router := gin.New()
	router.POST("/v1beta/models/*action", h.GeminiHandler)

	req := httptest.NewRequest(http.MethodPost, "/v1beta/models/gemini-3-pro-image-preview:unknownMethod", strings.NewReader(`{"contents":[]}`))
	req.Header.Set("Content-Type", "application/json")
	rr := httptest.NewRecorder()
	router.ServeHTTP(rr, req)

	if rr.Code != http.StatusNotFound {
		t.Fatalf("status = %d, want %d; body=%s", rr.Code, http.StatusNotFound, rr.Body.String())
	}

	var got handlers.ErrorResponse
	if err := json.Unmarshal(rr.Body.Bytes(), &got); err != nil {
		t.Fatalf("unmarshal error response: %v; body=%s", err, rr.Body.String())
	}

	wantMessage := "Method unknownMethod is not supported."
	if got.Error.Message != wantMessage {
		t.Fatalf("message = %q, want %q", got.Error.Message, wantMessage)
	}
	if got.Error.Type != "invalid_request_error" {
		t.Fatalf("type = %q, want %q", got.Error.Type, "invalid_request_error")
	}
}
