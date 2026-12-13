# frozen_string_literal: true

require "json"
require "net/http"
require "securerandom"

# Place in app/services/knowledg_ai_client.rb for Rails autoloading.
class KnowledgAiClient
  class Error < StandardError; end

  def initialize(url: ENV.fetch("KNOWLEDGAI_URL", "http://127.0.0.1:8000"), token: ENV["LIBRARY_TOKEN"])
    @base = URI(url)
    @token = token
  end

  def upload(path)
    File.open(path, "rb") do |file|
      request = Net::HTTP::Post.new("/documents")
      request.set_form([["files", file, { filename: File.basename(path) }]], "multipart/form-data")
      dispatch(request)
    end
  end

  def ask(question, session_id: SecureRandom.uuid)
    request = Net::HTTP::Post.new("/ask", "Content-Type" => "application/json")
    request.body = JSON.generate(question: question, session_id: session_id)
    dispatch(request)
  end

  private

  def dispatch(request)
    request["Authorization"] = "Bearer #{@token}" unless @token.to_s.empty?
    response = Net::HTTP.start(@base.host, @base.port, use_ssl: @base.scheme == "https",
                               open_timeout: 5, read_timeout: 90) do |connection|
      connection.request(request)
    end
    raise Error, "KnowledgAI returned HTTP #{response.code}" unless response.is_a?(Net::HTTPSuccess)

    JSON.parse(response.body)
  rescue Timeout::Error, SocketError, SystemCallError, EOFError, JSON::ParserError => error
    raise Error, "KnowledgAI request failed (#{error.class})"
  end
end
