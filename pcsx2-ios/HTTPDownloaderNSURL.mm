// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#if ! __has_feature(objc_arc)
	#error "Compile this with -fobjc-arc"
#endif

#import <Foundation/Foundation.h>

#include "common/HTTPDownloader.h"
#include "common/Console.h"
#include "common/Timer.h"

#include <atomic>
#include <cstring>
#include <mutex>

// NSURLSession backend. The base class polls request state; completions only fill the request.
class HTTPDownloaderNSURL final : public HTTPDownloader
{
public:
	HTTPDownloaderNSURL() = default;
	~HTTPDownloaderNSURL() override;

	bool Initialize(std::string user_agent);

protected:
	Request* InternalCreateRequest() override;
	void InternalPollRequests() override;
	bool StartRequest(HTTPDownloader::Request* request) override;
	void CloseRequest(HTTPDownloader::Request* request) override;

private:
	struct Request : HTTPDownloader::Request
	{
		std::mutex mutex;
		NSURLSessionTask* task = nil;
		// CloseRequest and the completion handler each run once. The later one deletes this.
		bool closed = false;
		bool finished = false;
	};

	static void Finish(Request* request, s32 status_code, std::string content_type, HTTPDownloader::Request::Data data);

	NSURLSession* m_session = nil;
	std::string m_user_agent;
};

HTTPDownloaderNSURL::~HTTPDownloaderNSURL()
{
	[m_session invalidateAndCancel];
	m_session = nil;
}

bool HTTPDownloaderNSURL::Initialize(std::string user_agent)
{
	m_user_agent = std::move(user_agent);

	NSURLSessionConfiguration* configuration = [NSURLSessionConfiguration ephemeralSessionConfiguration];
	configuration.requestCachePolicy = NSURLRequestReloadIgnoringLocalCacheData;
	configuration.timeoutIntervalForRequest = 30;
	configuration.timeoutIntervalForResource = 30;
	if (!m_user_agent.empty())
		configuration.HTTPAdditionalHeaders = @{@"User-Agent": [NSString stringWithUTF8String:m_user_agent.c_str()]};

	NSOperationQueue* queue = [[NSOperationQueue alloc] init];
	queue.maxConcurrentOperationCount = 1;
	queue.name = @"PCSX2.HTTP";
	m_session = [NSURLSession sessionWithConfiguration:configuration delegate:nil delegateQueue:queue];
	return m_session != nil;
}

HTTPDownloader::Request* HTTPDownloaderNSURL::InternalCreateRequest()
{
	return new Request();
}

void HTTPDownloaderNSURL::InternalPollRequests()
{
}

void HTTPDownloaderNSURL::Finish(Request* request, s32 status_code, std::string content_type, HTTPDownloader::Request::Data data)
{
	bool should_delete = false;
	{
		std::lock_guard lock(request->mutex);
		if (!request->closed)
		{
			request->status_code = status_code;
			request->content_type = std::move(content_type);
			request->data = std::move(data);
			request->state.store(Request::State::Complete, std::memory_order_release);
		}
		request->finished = true;
		should_delete = request->closed;
	}
	if (should_delete)
		delete request;
}

bool HTTPDownloaderNSURL::StartRequest(HTTPDownloader::Request* request)
{
	Request* req = static_cast<Request*>(request);
	NSString* url_string = [NSString stringWithUTF8String:req->url.c_str()];
	NSURL* url = url_string ? [NSURL URLWithString:url_string] : nil;
	if (!url)
	{
		Console.Error("HTTP request has an invalid URL");
		req->callback(HTTP_STATUS_ERROR, std::string(), req->data);
		delete req;
		return false;
	}

	NSMutableURLRequest* url_request = [NSMutableURLRequest requestWithURL:url];
	url_request.timeoutInterval = 30;
	url_request.cachePolicy = NSURLRequestReloadIgnoringLocalCacheData;
	if (req->type == Request::Type::Post)
	{
		url_request.HTTPMethod = @"POST";
		url_request.HTTPBody = [NSData dataWithBytes:req->post_data.data() length:req->post_data.size()];
		[url_request setValue:@"application/x-www-form-urlencoded" forHTTPHeaderField:@"Content-Type"];
	}

	NSURLSessionDataTask* task = [m_session dataTaskWithRequest:url_request
		completionHandler:^(NSData* data, NSURLResponse* response, NSError* error) {
			s32 status_code = HTTP_STATUS_ERROR;
			std::string content_type;
			HTTPDownloader::Request::Data body;
			if (!error && [response isKindOfClass:[NSHTTPURLResponse class]])
			{
				NSHTTPURLResponse* http = (NSHTTPURLResponse*)response;
				status_code = static_cast<s32>(http.statusCode);
				if (NSString* type = http.MIMEType)
					content_type = type.UTF8String;
				if (data.length > 0)
				{
					body.resize(data.length);
					std::memcpy(body.data(), data.bytes, data.length);
				}
			}

			Finish(req, status_code, std::move(content_type), std::move(body));
		}];

	{
		std::lock_guard lock(req->mutex);
		req->task = task;
	}
	req->state.store(Request::State::Started, std::memory_order_release);
	req->start_time = Common::Timer::GetCurrentValue();
	[task resume];
	return true;
}

void HTTPDownloaderNSURL::CloseRequest(HTTPDownloader::Request* request)
{
	Request* req = static_cast<Request*>(request);
	NSURLSessionTask* task = nil;
	bool should_delete = false;
	{
		std::lock_guard lock(req->mutex);
		req->closed = true;
		task = req->task;
		should_delete = req->finished;
	}
	[task cancel];
	if (should_delete)
		delete req;
}

std::unique_ptr<HTTPDownloader> HTTPDownloader::Create(std::string user_agent)
{
	std::unique_ptr<HTTPDownloaderNSURL> instance = std::make_unique<HTTPDownloaderNSURL>();
	if (!instance->Initialize(std::move(user_agent)))
		return {};
	return instance;
}
